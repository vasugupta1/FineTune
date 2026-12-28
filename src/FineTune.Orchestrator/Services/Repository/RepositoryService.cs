using Npgsql;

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

public interface IRepositoryService
{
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
