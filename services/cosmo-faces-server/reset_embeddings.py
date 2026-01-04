import argparse
import sqlite3
import sys
from pathlib import Path

DB_PATH_DEFAULT = "faces.db"


def connect(db_path: str) -> sqlite3.Connection:
    if not Path(db_path).exists():
        print(f"[ERROR] DB not found: {db_path}")
        sys.exit(1)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def delete_person(conn: sqlite3.Connection, name: str) -> None:
    row = conn.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()
    if not row:
        print(f"[INFO] No person named '{name}' found. Nothing to delete.")
        return
    person_id = int(row[0])

    deleted_emb = conn.execute("DELETE FROM embeddings WHERE person_id=?", (person_id,)).rowcount
    deleted_people = conn.execute("DELETE FROM people WHERE id=?", (person_id,)).rowcount
    conn.commit()

    print(f"[OK] Deleted person='{name}'  people_rows={deleted_people}  embeddings_rows={deleted_emb}")


def delete_all(conn: sqlite3.Connection) -> None:
    # order matters due to FK constraints
    deleted_emb = conn.execute("DELETE FROM embeddings").rowcount
    deleted_people = conn.execute("DELETE FROM people").rowcount
    conn.commit()
    print(f"[OK] Deleted ALL embeddings + people  people_rows={deleted_people}  embeddings_rows={deleted_emb}")


def clear_embeddings_keep_people(conn: sqlite3.Connection) -> None:
    # Useful if you want to keep the person list but redo enrollment
    deleted_emb = conn.execute("DELETE FROM embeddings").rowcount
    conn.execute("UPDATE people SET centroid=NULL, dim=NULL, updated_at=NULL").rowcount
    conn.commit()
    print(f"[OK] Deleted embeddings (kept people)  embeddings_rows={deleted_emb}  centroids_cleared=all")


def main():
    ap = argparse.ArgumentParser(description="Reset face embeddings in faces.db")
    ap.add_argument("--db", default=DB_PATH_DEFAULT, help="Path to faces.db")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--person", help="Delete one person (and their embeddings) by name")
    g.add_argument("--all", action="store_true", help="Delete ALL people and embeddings")
    g.add_argument("--clear-embeddings", action="store_true", help="Delete all embeddings but keep people rows")
    args = ap.parse_args()

    conn = connect(args.db)
    try:
        if args.person:
            delete_person(conn, args.person)
        elif args.all:
            delete_all(conn)
        elif args.clear_embeddings:
            clear_embeddings_keep_people(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
