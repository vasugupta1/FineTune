using Npgsql;

namespace FineTune.Orchestrator.Services.Repository;

public interface IRepositoryService
{
    Task InsertFineTuneJobAsync(
        Guid jobId,
        string baseModel,
        string datasetPath,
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

    public async Task InsertFineTuneJobAsync(
        Guid jobId,
        string baseModel,
        string datasetPath,
        string outputDir, 
        int epochs, 
        double learningRate,
        CancellationToken cancellationToken
    )
    {
        await using var cmd = _datasource.CreateCommand("""
            INSERT INTO finetune_jobs (id, status, base_model, dataset_path, output_dir, hyperparameters)
            VALUES ($1, 'queued', $2, $3, $4, jsonb_build_object('epochs', $5, 'learningRate', $6))
            """);

        cmd.Parameters.AddWithValue(jobId);
        cmd.Parameters.AddWithValue(baseModel);
        cmd.Parameters.AddWithValue(datasetPath);
        cmd.Parameters.AddWithValue(outputDir);
        cmd.Parameters.AddWithValue(epochs);
        cmd.Parameters.AddWithValue(learningRate);

        await cmd.ExecuteNonQueryAsync(cancellationToken);
    }
}
