using FineTune.Orchestrator.Configuration;
using FineTune.Orchestrator.Services.Repository;
using JasperFx;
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
    opts.PersistMessagesWithPostgresqlUsingDataSourceFromContainer(schemaName: "wolverine")
        .EnableMessageTransport(transport => transport.AutoProvision());
    opts.Policies.UseDurableLocalQueues();
});
builder.Services.AddTransient<IRepositoryService, RepositoryService>();

var app = builder.Build();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.UseHttpsRedirection();

app.MapGet("/", () => Results.Ok())
    .WithName("Index");

app.MapWolverineEndpoints();

return await app.RunJasperFxCommands(args);
