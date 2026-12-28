using FineTune.Orchestrator.Services.Http;
using FineTune.Orchestrator.Services.Repository;
using Wolverine.Http;

namespace FineTune.Orchestrator.Features;

public record SubmitFinetuneRequest(
    string BaseModel,
    Guid DatasetId,
    int Epochs,
    double LearningRate
);

public record SubmitFinetuneResponse(Guid JobId, Guid TemplateId, string Message);

public static class SubmitFinetuneEndpoint
{
    [WolverinePost("/jobs")]
    public static async Task<IResult> Post(
        SubmitFinetuneRequest request,
        IRepositoryService repository,
        IHuggingFace huggingFace,
        CancellationToken cancellationToken
    )
    {
        var template = await repository.GetModelTemplateByBaseModelAsync(request.BaseModel, cancellationToken);
        if (template is null)
        {
            var modelTemplate = await huggingFace.DownloadModelTemplateAsync(
                modelName: request.BaseModel,
                cancellationToken: cancellationToken);

            template = await repository.UpsertModelTemplateAsync(
                baseModel: request.BaseModel,
                source: ModelTemplateSource.HuggingFace,
                sourceRevision: modelTemplate.SourceRevision,
                chatTemplate: modelTemplate.ChatTemplate,
                tokenizerConfigJson: modelTemplate.TokenizerConfigJson,
                overwriteCustom: false,
                cancellationToken: cancellationToken
            );
        }

        var jobId = Guid.NewGuid();
        var outputDir = $"/shared/artifacts/run-{jobId}";
        await repository.InsertFineTuneJobAsync(
            jobId,
            request.BaseModel,
            request.DatasetId,
            template.Id,
            outputDir,
            request.Epochs,
            request.LearningRate,
            cancellationToken);

        return Results.Ok(new SubmitFinetuneResponse(jobId, template.Id, "request submitted"));
    }
}
