var builder = DistributedApplication.CreateBuilder(args);

var postgresUser = builder.AddParameter("postgres-user");
var postgresPassword = builder.AddParameter("postgres-password", secret: true);

var postgres = builder.AddPostgres("postgres", userName: postgresUser, password: postgresPassword)
    .WithDataVolume()
    .WithPgAdmin();

var finetuneDb = postgres.AddDatabase("finetune-db", databaseName: "finetune");

var migrator = builder.AddExecutable("migrator", "go", "../../FineTune.Migrator", "run", ".")
    .WithReference(finetuneDb)
    .WithEnvironment("DATABASE_URL", $"{finetuneDb.Resource.UriExpression}?sslmode=disable")
    .WaitFor(finetuneDb);


var hfToken = builder.AddParameterFromConfiguration("hf-token", "HF_TOKEN", secret:true);

var orchestrator = builder.AddProject<Projects.FineTune_Orchestrator>("orchestrator")
    .WithReference(finetuneDb)
    .WithEnvironment("DatabaseSettings__ConnectionString", finetuneDb)
    .WithEnvironment("HFSettings__Token", hfToken)
    .WaitFor(finetuneDb)
    .WaitForCompletion(migrator);

var grafana = builder.AddContainer("grafana", "grafana/grafana", "latest")
    .WithHttpEndpoint(targetPort: 3000, name: "http")
    .WithVolume("finetune-grafana-data", "/var/lib/grafana")
    .WithBindMount("./grafana/provisioning", "/etc/grafana/provisioning", isReadOnly: true)
    .WithBindMount("./grafana/dashboards", "/var/lib/grafana/dashboards", isReadOnly: true)
    .WithEnvironment("GF_AUTH_ANONYMOUS_ENABLED", "true")
    .WithEnvironment("GF_AUTH_ANONYMOUS_ORG_ROLE", "Admin")
    .WithEnvironment("GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH", "/var/lib/grafana/dashboards/finetune-overview.json")
    .WithEnvironment("POSTGRES_HOST", postgres.Resource.PrimaryEndpoint.Property(EndpointProperty.Host))
    .WithEnvironment("POSTGRES_PORT", postgres.Resource.PrimaryEndpoint.Property(EndpointProperty.Port))
    .WithEnvironment("POSTGRES_DB", finetuneDb.Resource.DatabaseName)
    .WithEnvironment("POSTGRES_USER", postgresUser)
    .WithEnvironment("POSTGRES_PASSWORD", postgresPassword)
    .WaitFor(finetuneDb)
    .WaitForCompletion(migrator);

// var modelName = builder.AddParameter("model-name");
// var maxSeqLength = builder.AddParameter("max-seq-length");
// var loadIn4Bit = builder.AddParameter("load-in-4bit");
// var fastInference = builder.AddParameter("fast-inference");

// var finetune = builder.AddPythonApp("finetune", "../..", "src/FineTune.Worker/main.py")
//     .WithUv(install: false)
//     .WithEnvironment("MODEL_NAME", modelName)
//     .WithEnvironment("MAX_SEQ_LENGTH", maxSeqLength)
//     .WithEnvironment("LOAD_IN_4BIT", loadIn4Bit)
//     .WithEnvironment("FAST_INFERENCE", fastInference);

builder.Build().Run();
