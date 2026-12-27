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
	if len(entries) != 1 {
		t.Fatalf("expected 1 migration file, got %d", len(entries))
	}

	fileName := entries[0].Name()
	m := dbmate.Migration{
		FileName: fileName,
		FilePath: "db/migrations/" + fileName,
		FS:       migrationsFS,
		Version:  "20261227170800",
	}

	sections, err := m.Parse()
	if err != nil {
		t.Fatalf("dbmate failed parsing migration %s: %v", fileName, err)
	}
	if len(sections) != 1 {
		t.Fatalf("expected 1 migration section, got %d", len(sections))
	}

	upSQL := sections[0].Up
	downSQL := sections[0].Down

	requiredUp := []string{
		"CREATE TABLE IF NOT EXISTS finetune_jobs",
		"id UUID PRIMARY KEY",
		"status TEXT NOT NULL",
		"base_model TEXT NOT NULL",
		"dataset_path TEXT NOT NULL",
		"output_dir TEXT NOT NULL",
		"hyperparameters JSONB NOT NULL",
	}
	for _, token := range requiredUp {
		if !strings.Contains(upSQL, token) {
			t.Errorf("migrate:up SQL missing expected definition %q", token)
		}
	}

	if !strings.Contains(downSQL, "DROP TABLE IF EXISTS finetune_jobs") {
		t.Errorf("migrate:down SQL missing DROP TABLE statement: %q", downSQL)
	}
}
