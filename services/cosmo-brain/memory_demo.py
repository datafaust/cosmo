from pathlib import Path

from generic_fact_store import GenericFactStore

def main():
    # Put the DB somewhere predictable (adjust if you want)
    db_path = Path(__file__).resolve().parent / "data" / "cosmo_memory.sqlite3"

    store = GenericFactStore(db_path)

    person_id = "fausto"

    print("=== Remember: fausto likes potato chips ===")
    store.remember_like(person_id, "potato chips")
    store.remember_like(person_id, "potato chips")
    print(store.list_likes(person_id))


    print("=== List likes (expect: ['potato chips']) ===")
    likes = store.list_likes(person_id)
    print(likes)

    print("=== Forget: fausto likes potato chips ===")
    store.forget_like(person_id, "potato chips")

    print("=== List likes (expect: []) ===")
    likes = store.list_likes(person_id)
    print(likes)

if __name__ == "__main__":
    main()
