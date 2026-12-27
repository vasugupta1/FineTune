using FineTune.Orchestrator.Services.Repository;
using Wolverine.Http;

namespace FineTune.Orchestrator.Features;

public record SubmitFinetuneRequest(
    string BaseModel,
    string DatasetPath,
    int Epochs,
    double LearningRate
);

public record SubmitFinetuneResponse(Guid JobId, string Message );

public static class SubmitFinetuneEndpoint
{
    [WolverinePost("/jobs")]
    public static async Task<IResult> Post(
        SubmitFinetuneRequest request,
        IRepositoryService repository,
        CancellationToken cancellationToken
    )
    {
        var jobId = Guid.NewGuid();
        var outputDir = $"/shared/artifacts/run-{jobId}";

        await repository.InsertFineTuneJobAsync(
            jobId, 
            request.BaseModel, 
            request.DatasetPath, 
            outputDir, 
            request.Epochs, 
            request.LearningRate, 
            cancellationToken);

        return Results.Ok(new SubmitFinetuneResponse(jobId, "request submitted"));
    }
}
