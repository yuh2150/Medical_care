"""Apply immutable, numbered schema migrations before serving requests."""

from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import Engine, create_engine, inspect, text

VERSIONS = Path(__file__).with_name("versions")
_ADD_COLUMN = re.compile(r"^ALTER TABLE (\w+) ADD COLUMN (\w+)\b", re.IGNORECASE)


def upgrade_database(engine: Engine) -> list[str]:
    scripts = sorted(VERSIONS.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    versions = [script.name[:4] for script in scripts]
    if len(versions) != len(set(versions)):
        raise RuntimeError("Duplicate migration version")
    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(672459301)"))
        connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version VARCHAR(4) PRIMARY KEY, name VARCHAR(255) NOT NULL, applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
        )
        applied = set(connection.execute(text("SELECT version FROM schema_migrations")).scalars())
        if applied.difference(versions):
            raise RuntimeError("Database schema has an unknown or newer migration version")
        completed = []
        for script in scripts:
            version = script.name[:4]
            if version in applied:
                continue
            for raw in script.read_text(encoding="utf-8").split(";"):
                statement = raw.strip()
                if not statement:
                    continue
                if connection.dialect.name == "sqlite":
                    statement = re.sub(
                        r"\bSERIAL\s+PRIMARY\s+KEY\b", "INTEGER PRIMARY KEY", statement, flags=re.IGNORECASE
                    )
                match = _ADD_COLUMN.match(statement)
                if match and match.group(2) in {
                    column["name"] for column in inspect(connection).get_columns(match.group(1))
                }:
                    continue
                connection.execute(text(statement))
            connection.execute(
                text("INSERT INTO schema_migrations (version, name) VALUES (:version, :name)"),
                {"version": version, "name": script.name},
            )
            completed.append(version)
    return completed


def main() -> None:
    from medical_ai.core.settings import ApplicationSettings

    engine = create_engine(ApplicationSettings.from_env().database_url, pool_pre_ping=True)
    try:
        print("Applied migrations:", ", ".join(upgrade_database(engine)) or "none")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
