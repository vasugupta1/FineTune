var builder = DistributedApplication.CreateBuilder(args);

var finetune = builder.AddPythonApp("finetune", "../..", "src/finetune/main.py")
    .WithUv(install: false);

builder.Build().Run();








