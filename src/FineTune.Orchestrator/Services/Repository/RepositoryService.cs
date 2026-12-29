using Npgsql;
using NpgsqlTypes;

namespace FineTune.Orchestrator.Services.Repository;

public enum ModelTemplateSource
{
    HuggingFace,
    Custom
}

public record ModelTemplateRecord(
    Guid Id,
    string BaseModel,
    ModelTemplateSource Source,
    string? SourceRevision,
    string ChatTemplate,
    string TokenizerConfigJson,
    DateTimeOffset CreatedAt,
    DateTimeOffset UpdatedAt
);

public record ParsedDatasetExample(
    string MessagesJson,
    string MetadataJson
);

public record CreateDatasetCommand(
    string Name,
    string Version,
    string? Description,
    IReadOnlyList<ParsedDatasetExample> Train,
    IReadOnlyList<ParsedDatasetExample>? Validation = null,
    IReadOnlyList<ParsedDatasetExample>? Test = null
);

public record CreatedDatasetRecord(
    Guid DatasetId,
    string Name,
    string Version,
    Dictionary<string, int> Counts
);

public sealed class DatasetConflictException : Exception
{
    public Guid ExistingDatasetId { get; }
    public string DatasetName { get; }
    public string Version { get; }

    public DatasetConflictException(Guid existingDatasetId, string datasetName, string version)
        : base($"Dataset '{datasetName}' version '{version}' already exists with id '{existingDatasetId}'.")
    {
        ExistingDatasetId = existingDatasetId;
        DatasetName = datasetName;
        Version = version;
    }
}

public interface IRepositoryService
{
    Task<CreatedDatasetRecord> CreateDatasetAsync(
        CreateDatasetCommand command,
        CancellationToken cancellationToken = default
    );

    Task<ModelTemplateRecord?> GetModelTemplateByBaseModelAsync(
        string baseModel,
        CancellationToken cancellationToken = default
    );

    Task<ModelTemplateRecord> UpsertModelTemplateAsync(
        string baseModel,
        ModelTemplateSource source,
        string? sourceRevision,
        string chatTemplate,
        string tokenizerConfigJson,
        bool overwriteCustom = false,
        CancellationToken cancellationToken = default
    );

    Task InsertFineTuneJobAsync(
        Guid jobId,
        string baseModel,
        Guid datasetId,
        Guid templateId,
        string outputDir,
        int epochs,
        double learningRate,
        CancellationToken cancellationToken
    );
}

public class RepositoryService : IRepositoryService
{
    private readonly NpgsqlDataSource _datasource;

    public RepositoryService(NpgsqlDataSource datasource)
    {
        _datasource = datasource;
    }

    public async Task<CreatedDatasetRecord> CreateDatasetAsync(
        CreateDatasetCommand command,
        CancellationToken cancellationToken = default
    )
    {
        await using var conn = await _datasource.OpenConnectionAsync(cancellationToken);
        await using var tx = await conn.BeginTransactionAsync(cancellationToken);

        await using (var existingCmd = new NpgsqlCommand(
                         "SELECT id FROM datasets WHERE name = $1 AND version = $2",
                         conn,
                         tx))
        {
            existingCmd.Parameters.AddWithValue(command.Name);
            existingCmd.Parameters.AddWithValue(command.Version);

            var existing = await existingCmd.ExecuteScalarAsync(cancellationToken);
            if (existing is Guid existingId)
            {
                throw new DatasetConflictException(existingId, command.Name, command.Version);
            }
        }

        var datasetId = Guid.NewGuid();

        await using (var insertDatasetCmd = new NpgsqlCommand(
                         """
                         INSERT INTO datasets (id, name, version, description)
                         VALUES ($1, $2, $3, $4)
                         """,
                         conn,
                         tx))
        {
            insertDatasetCmd.Parameters.AddWithValue(datasetId);
            insertDatasetCmd.Parameters.AddWithValue(command.Name);
            insertDatasetCmd.Parameters.AddWithValue(command.Version);
            insertDatasetCmd.Parameters.AddWithValue((object?)command.Description ?? DBNull.Value);

            await insertDatasetCmd.ExecuteNonQueryAsync(cancellationToken);
        }

        var splitMap = new (string SplitName, IReadOnlyList<ParsedDatasetExample>? Examples)[]
        {
            ("train", command.Train),
            ("validation", command.Validation),
            ("test", command.Test)
        };

        var counts = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["train"] = 0,
            ["validation"] = 0,
            ["test"] = 0
        };

        await using (var importer = await conn.BeginBinaryImportAsync(
                         """
                         COPY dataset_examples (id, dataset_id, split, ordinal, messages, metadata)
                         FROM STDIN (FORMAT BINARY)
                         """,
                         cancellationToken))
        {
            foreach (var (splitName, examples) in splitMap)
            {
                if (examples is null || examples.Count == 0)
                {
                    continue;
                }

                for (var ordinal = 0; ordinal < examples.Count; ordinal++)
                {
                    var example = examples[ordinal];

                    await importer.StartRowAsync(cancellationToken);
                    await importer.WriteAsync(Guid.NewGuid(), NpgsqlDbType.Uuid, cancellationToken);
                    await importer.WriteAsync(datasetId, NpgsqlDbType.Uuid, cancellationToken);
                    await importer.WriteAsync(splitName, NpgsqlDbType.Text, cancellationToken);
                    await importer.WriteAsync(ordinal, NpgsqlDbType.Integer, cancellationToken);
                    await importer.WriteAsync(example.MessagesJson, NpgsqlDbType.Jsonb, cancellationToken);
                    await importer.WriteAsync(example.MetadataJson, NpgsqlDbType.Jsonb, cancellationToken);
                }

                counts[splitName] = examples.Count;
            }

            await importer.CompleteAsync(cancellationToken);
        }

        await tx.CommitAsync(cancellationToken);

        return new CreatedDatasetRecord(datasetId, command.Name, command.Version, counts);
    }

    public async Task<ModelTemplateRecord?> GetModelTemplateByBaseModelAsync(
        string baseModel,
        CancellationToken cancellationToken = default
    )
    {
        await using var cmd = _datasource.CreateCommand("""
            SELECT id, base_model, source, source_revision, chat_template, tokenizer_config::text, created_at, updated_at
            FROM model_templates
            WHERE base_model = $1
            """);

        cmd.Parameters.AddWithValue(baseModel);

        await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
        if (!await reader.ReadAsync(cancellationToken))
        {
            return null;
        }

        return MapModelTemplate(reader);
    }

    public async Task<ModelTemplateRecord> UpsertModelTemplateAsync(
        string baseModel,
        ModelTemplateSource source,
        string? sourceRevision,
        string chatTemplate,
        string tokenizerConfigJson,
        bool overwriteCustom = false,
        CancellationToken cancellationToken = default
    )
    {
        await using var cmd = _datasource.CreateCommand("""
            INSERT INTO model_templates (id, base_model, source, source_revision, chat_template, tokenizer_config)
            VALUES ($1, $2, $3, $4, $5, $6::jsonb)
            ON CONFLICT (base_model) DO UPDATE
            SET source = CASE
                    WHEN model_templates.source = 'custom' AND NOT $7 THEN model_templates.source
                    ELSE EXCLUDED.source
                END,
                source_revision = CASE
                    WHEN model_templates.source = 'custom' AND NOT $7 THEN model_templates.source_revision
                    ELSE EXCLUDED.source_revision
                END,
                chat_template = CASE
                    WHEN model_templates.source = 'custom' AND NOT $7 THEN model_templates.chat_template
                    ELSE EXCLUDED.chat_template
                END,
                tokenizer_config = CASE
                    WHEN model_templates.source = 'custom' AND NOT $7 THEN model_templates.tokenizer_config
                    ELSE EXCLUDED.tokenizer_config
                END,
                updated_at = CASE
                    WHEN model_templates.source = 'custom' AND NOT $7 THEN model_templates.updated_at
                    ELSE NOW()
                END
            RETURNING id, base_model, source, source_revision, chat_template, tokenizer_config::text, created_at, updated_at
            """);

        cmd.Parameters.AddWithValue(Guid.NewGuid());
        cmd.Parameters.AddWithValue(baseModel);
        cmd.Parameters.AddWithValue(ToDatabaseSource(source));
        cmd.Parameters.AddWithValue((object?)sourceRevision ?? DBNull.Value);
        cmd.Parameters.AddWithValue(chatTemplate);
        cmd.Parameters.AddWithValue(string.IsNullOrWhiteSpace(tokenizerConfigJson) ? "{}" : tokenizerConfigJson);
        cmd.Parameters.AddWithValue(overwriteCustom);

        await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
        await reader.ReadAsync(cancellationToken);
        return MapModelTemplate(reader);
    }

    private static ModelTemplateRecord MapModelTemplate(NpgsqlDataReader reader) =>
        new(
            reader.GetGuid(0),
            reader.GetString(1),
            ParseDatabaseSource(reader.GetString(2)),
            reader.IsDBNull(3) ? null : reader.GetString(3),
            reader.GetString(4),
            reader.GetString(5),
            reader.GetFieldValue<DateTimeOffset>(6),
            reader.GetFieldValue<DateTimeOffset>(7)
        );

    private static string ToDatabaseSource(ModelTemplateSource source) =>
        source switch
        {
            ModelTemplateSource.HuggingFace => "huggingface",
            ModelTemplateSource.Custom => "custom",
            _ => throw new ArgumentOutOfRangeException(nameof(source), source, "Unsupported model template source.")
        };

    private static ModelTemplateSource ParseDatabaseSource(string value) =>
        value switch
        {
            "huggingface" => ModelTemplateSource.HuggingFace,
            "custom" => ModelTemplateSource.Custom,
            _ => throw new InvalidOperationException($"Unexpected model_templates.source value '{value}'.")
        };

    public async Task InsertFineTuneJobAsync(
        Guid jobId,
        string baseModel,
        Guid datasetId,
        Guid templateId,
        string outputDir,
        int epochs,
        double learningRate,
        CancellationToken cancellationToken
    )
    {
        await using var cmd = _datasource.CreateCommand("""
            INSERT INTO finetune_jobs (id, status, base_model, dataset_id, template_id, output_dir, hyperparameters)
            VALUES ($1, 'queued', $2, $3, $4, $5, jsonb_build_object('epochs', $6, 'learningRate', $7))
            """);

        cmd.Parameters.AddWithValue(jobId);
        cmd.Parameters.AddWithValue(baseModel);
        cmd.Parameters.AddWithValue(datasetId);
        cmd.Parameters.AddWithValue(templateId);
        cmd.Parameters.AddWithValue(outputDir);
        cmd.Parameters.AddWithValue(epochs);
        cmd.Parameters.AddWithValue(learningRate);

        await cmd.ExecuteNonQueryAsync(cancellationToken);
    }
}
