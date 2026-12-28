package main

import (
	"io/fs"
	"strings"
	"testing"
	"time"

	"github.com/amacneil/dbmate/v2/pkg/dbmate"
)

func TestResolveConnectionString(t *testing.T) {
	env := map[string]string{
		"ConnectionStrings__finetune-db": "Host=localhost;Port=5432;Database=finetune;Username=postgres;Password=postgres",
	}
	lookup := func(k string) (string, bool) {
		v, ok := env[k]
		return v, ok
	}

	got, source, err := resolveConnectionString("", lookup)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if source != "ConnectionStrings__finetune-db" {
		t.Fatalf("expected source ConnectionStrings__finetune-db, got %s", source)
	}
	if got != env["ConnectionStrings__finetune-db"] {
		t.Fatalf("unexpected connection string %q", got)
	}
}

func TestParseDatabaseURL(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "postgres uri adds default sslmode=disable",
			in:   "postgresql://postgres:secret@localhost:5432/finetune",
			want: "postgresql://postgres:secret@localhost:5432/finetune?sslmode=disable",
		},
		{
			name: "postgres uri preserves explicit sslmode",
			in:   "postgresql://postgres:secret@localhost:5432/finetune?sslmode=require",
			want: "postgresql://postgres:secret@localhost:5432/finetune?sslmode=require",
		},
		{
			name: "npgsql ado.net format",
			in:   "Host=localhost;Port=5432;Database=finetune;Username=postgres;Password=p@ss:word;SSL Mode=Disable",
			want: "postgres://postgres:p%40ss%3Aword@localhost:5432/finetune?sslmode=disable",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			u, err := parseDatabaseURL(tc.in)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if u.String() != tc.want {
				t.Fatalf("got %q, want %q", u.String(), tc.want)
			}
		})
	}
}

func TestDbmateEmbeddedMigrations(t *testing.T) {
	u, err := parseDatabaseURL("postgres://postgres:postgres@localhost:5432/finetune")
	if err != nil {
		t.Fatalf("parseDatabaseURL: %v", err)
	}

	db := newMigrator(u, 5*time.Second, false)
	if _, err := db.Driver(); err != nil {
		t.Fatalf("expected postgres driver to initialize: %v", err)
	}

	entries, err := fs.ReadDir(migrationsFS, "db/migrations")
	if err != nil {
		t.Fatalf("failed reading embedded db/migrations: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("expected 2 migration files, got %d", len(entries))
	}

	expectations := []struct {
		version      string
		requiredUp   []string
		requiredDown []string
	}{
		{
			version: "20261227170800",
			requiredUp: []string{
				"CREATE TABLE IF NOT EXISTS finetune_jobs",
				"id UUID PRIMARY KEY",
				"status TEXT NOT NULL",
				"base_model TEXT NOT NULL",
				"dataset_path TEXT NOT NULL",
				"output_dir TEXT NOT NULL",
				"hyperparameters JSONB NOT NULL",
			},
			requiredDown: []string{
				"DROP TABLE IF EXISTS finetune_jobs",
			},
		},
		{
			version: "20261228110000",
			requiredUp: []string{
				"CREATE TABLE datasets",
				"CREATE TABLE dataset_examples",
				"CREATE TABLE model_templates",
				"ALTER TABLE finetune_jobs",
				"ADD COLUMN dataset_id UUID NOT NULL REFERENCES datasets(id)",
				"ADD COLUMN template_id UUID NOT NULL REFERENCES model_templates(id)",
				"CREATE INDEX idx_finetune_jobs_queued_fifo",
				"CREATE TABLE finetune_job_metrics",
			},
			requiredDown: []string{
				"DROP TABLE IF EXISTS finetune_job_metrics",
				"DROP TABLE IF EXISTS model_templates",
				"DROP TABLE IF EXISTS dataset_examples",
				"DROP TABLE IF EXISTS datasets",
			},
		},
	}

	for i, exp := range expectations {
		fileName := entries[i].Name()
		if !strings.HasPrefix(fileName, exp.version+"_") {
			t.Fatalf("expected migration %d to start with %s_, got %s", i, exp.version, fileName)
		}

		m := dbmate.Migration{
			FileName: fileName,
			FilePath: "db/migrations/" + fileName,
			FS:       migrationsFS,
			Version:  exp.version,
		}

		sections, err := m.Parse()
		if err != nil {
			t.Fatalf("dbmate failed parsing migration %s: %v", fileName, err)
		}
		if len(sections) != 1 {
			t.Fatalf("expected 1 migration section in %s, got %d", fileName, len(sections))
		}

		upSQL := sections[0].Up
		downSQL := sections[0].Down

		for _, token := range exp.requiredUp {
			if !strings.Contains(upSQL, token) {
				t.Errorf("migration %s migrate:up SQL missing expected definition %q", fileName, token)
			}
		}

		for _, token := range exp.requiredDown {
			if !strings.Contains(downSQL, token) {
				t.Errorf("migration %s migrate:down SQL missing expected statement %q", fileName, token)
			}
		}
	}
}
