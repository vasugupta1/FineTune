package main

import (
	"embed"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/amacneil/dbmate/v2/pkg/dbmate"
	_ "github.com/amacneil/dbmate/v2/pkg/driver/postgres"
)

//go:embed db/migrations/*.sql
var migrationsFS embed.FS

func main() {
	dsnFlag := flag.String("url", "", "Database URL or connection string (defaults to DATABASE_URL / Aspire connection string)")
	timeoutFlag := flag.Duration("wait-timeout", 60*time.Second, "Timeout waiting for database readiness")
	noWaitFlag := flag.Bool("no-wait", false, "Disable waiting for database readiness before running")
	flag.Parse()

	action := "up"
	if flag.NArg() > 0 {
		action = strings.ToLower(flag.Arg(0))
	}

	rawConnStr, source, err := resolveConnectionString(*dsnFlag, os.LookupEnv)
	if err != nil {
		log.Fatalf("failed to resolve database connection string: %v", err)
	}

	dbURL, err := parseDatabaseURL(rawConnStr)
	if err != nil {
		log.Fatalf("invalid connection string from %s: %v", source, err)
	}

	db := newMigrator(dbURL, *timeoutFlag, !*noWaitFlag)

	log.Printf("running dbmate %q against PostgreSQL (configured via %s)...", action, source)

	switch action {
	case "up", "migrate":
		err = db.CreateAndMigrate()
	case "down", "rollback":
		err = db.Rollback()
	case "status":
		_, err = db.Status(false)
	case "wait":
		err = db.Wait()
	default:
		log.Fatalf("unknown command %q (supported: up, migrate, down, rollback, status, wait)", action)
	}

	if err != nil {
		log.Fatalf("dbmate %s failed: %v", action, err)
	}

	log.Printf("dbmate %s completed successfully", action)
}

func newMigrator(dbURL *url.URL, waitTimeout time.Duration, waitBefore bool) *dbmate.DB {
	db := dbmate.New(dbURL)
	db.FS = migrationsFS
	db.MigrationsDir = []string{"db/migrations"}
	db.AutoDumpSchema = false
	db.WaitBefore = waitBefore
	db.WaitTimeout = waitTimeout
	db.UseMigrationLock = true
	return db
}

func resolveConnectionString(flagValue string, lookupEnv func(string) (string, bool)) (value string, source string, err error) {
	if strings.TrimSpace(flagValue) != "" {
		return strings.TrimSpace(flagValue), "-url flag", nil
	}

	envCandidates := []string{
		"DATABASE_URL",
		"ConnectionStrings__finetune-db",
		"ConnectionStrings__finetune_db",
		"DatabaseSettings__ConnectionString",
	}

	for _, key := range envCandidates {
		if val, ok := lookupEnv(key); ok && strings.TrimSpace(val) != "" {
			return strings.TrimSpace(val), key, nil
		}
	}

	return "", "", errors.New("no connection string found; set DATABASE_URL, ConnectionStrings__finetune-db, DatabaseSettings__ConnectionString, or pass -url")
}

func parseDatabaseURL(raw string) (*url.URL, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, errors.New("connection string is empty")
	}

	lower := strings.ToLower(trimmed)
	if strings.HasPrefix(lower, "postgres://") || strings.HasPrefix(lower, "postgresql://") {
		u, err := url.Parse(trimmed)
		if err != nil {
			return nil, err
		}
		ensureDefaultSSLMode(u)
		return u, nil
	}

	if !isAdoNetConnectionString(trimmed) {
		return nil, fmt.Errorf("unsupported connection string format; expected postgres:// URL or key=value pairs")
	}

	params := make(map[string]string)
	for _, part := range strings.Split(trimmed, ";") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		k, v, ok := strings.Cut(part, "=")
		if !ok {
			return nil, fmt.Errorf("malformed connection string segment %q", part)
		}
		key := strings.ToLower(strings.TrimSpace(k))
		val := strings.Trim(strings.TrimSpace(v), `"'`)
		params[key] = val
	}

	host := firstNonEmpty(params, "host", "server", "data source")
	if host == "" {
		host = "localhost"
	}
	port := firstNonEmpty(params, "port")
	database := firstNonEmpty(params, "database", "initial catalog")
	username := firstNonEmpty(params, "username", "user id", "uid", "user")
	password, hasPassword := firstPresent(params, "password", "pwd")
	sslMode := firstNonEmpty(params, "ssl mode", "sslmode")

	hostPort := host
	if port != "" {
		hostPort = net.JoinHostPort(host, port)
	}

	u := &url.URL{
		Scheme: "postgres",
		Host:   hostPort,
		Path:   "/" + database,
	}

	if username != "" {
		if hasPassword {
			u.User = url.UserPassword(username, password)
		} else {
			u.User = url.User(username)
		}
	}

	if sslMode != "" {
		q := u.Query()
		q.Set("sslmode", mapAdoSslMode(sslMode))
		u.RawQuery = q.Encode()
	} else {
		ensureDefaultSSLMode(u)
	}

	return u, nil
}

func ensureDefaultSSLMode(u *url.URL) {
	q := u.Query()
	if q.Get("sslmode") == "" {
		q.Set("sslmode", "disable")
		u.RawQuery = q.Encode()
	}
}

func isAdoNetConnectionString(s string) bool {
	if strings.Contains(s, ";") {
		return true
	}
	lower := strings.ToLower(s)
	return strings.Contains(lower, "host=") ||
		strings.Contains(lower, "username=") ||
		strings.Contains(lower, "database=") ||
		strings.Contains(lower, "user id=") ||
		strings.Contains(lower, "server=")
}

func firstNonEmpty(m map[string]string, keys ...string) string {
	for _, k := range keys {
		if v := m[k]; v != "" {
			return v
		}
	}
	return ""
}

func firstPresent(m map[string]string, keys ...string) (string, bool) {
	for _, k := range keys {
		if v, ok := m[k]; ok {
			return v, true
		}
	}
	return "", false
}

func mapAdoSslMode(mode string) string {
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case "disable":
		return "disable"
	case "allow":
		return "allow"
	case "prefer":
		return "prefer"
	case "require":
		return "require"
	case "verifyca", "verify-ca":
		return "verify-ca"
	case "verifyfull", "verify-full":
		return "verify-full"
	default:
		return strings.ToLower(strings.TrimSpace(mode))
	}
}
