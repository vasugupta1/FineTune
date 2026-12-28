using System.Net.Http.Headers;
using FineTune.Orchestrator.Configuration;
using FineTune.Orchestrator.Services.Http;
using FineTune.Orchestrator.Services.Repository;
using JasperFx;
using Microsoft.Extensions.Options;
using Wolverine;
using Wolverine.Http;
using Wolverine.Postgresql;

var builder = WebApplication.CreateBuilder(args);

var databaseSection = builder.Configuration.GetSection(DatabaseSettings.SectionName);
var databaseSettings = databaseSection.Get<DatabaseSettings>() ?? new DatabaseSettings();

var connectionString = builder.Configuration.GetConnectionString("finetune-db");
if (string.IsNullOrWhiteSpace(connectionString))
{
    connectionString = databaseSettings.ConnectionString;
}

ArgumentException.ThrowIfNullOrWhiteSpace(
    connectionString,
    $"{DatabaseSettings.SectionName}:{nameof(DatabaseSettings.ConnectionString)}");

builder.Services.Configure<DatabaseSettings>(options =>
{
    options.ConnectionString = connectionString;
});

builder.Services.AddOpenApi();
builder.Services.AddNpgsqlDataSource(connectionString);
builder.Services.AddWolverineHttp();
builder.Host.UseWolverine(opts =>
{
    opts.UseRuntimeCompilation();
    opts.PersistMessagesWithPostgresqlUsingDataSourceFromContainer(schemaName: "wolverine")
        .EnableMessageTransport(transport => transport.AutoProvision());
    opts.Policies.UseDurableLocalQueues();
});
builder.Services.AddTransient<IRepositoryService, RepositoryService>();
builder.Services.AddOptions<HFSettings>()
    .BindConfiguration(HFSettings.SectionName)
    .ValidateDataAnnotations()
    .ValidateOnStart();

builder.Services.AddHttpClient(nameof(HuggingFace), (sp, client) =>
{
    var settings = sp.GetRequiredService<IOptions<HFSettings>>().Value;
    client.BaseAddress = new Uri(settings.BaseUrl.TrimEnd('/') + "/");
    client.Timeout = TimeSpan.FromSeconds(settings.TimeoutSeconds);
    client.DefaultRequestHeaders.UserAgent.ParseAdd("FineTune.Orchestrator/1.0");

    if (!string.IsNullOrWhiteSpace(settings.Token))
    {
        client.DefaultRequestHeaders.Authorization =
            new AuthenticationHeaderValue("Bearer", settings.Token.Trim());
    }
});
builder.Services.AddTransient<IHuggingFace, HuggingFace>();

var app = builder.Build();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.UseHttpsRedirection();

app.MapGet("/healthcheck", () => Results.Ok())
    .WithName("healthcheck");

app.MapWolverineEndpoints();

return await app.RunJasperFxCommands(args);
