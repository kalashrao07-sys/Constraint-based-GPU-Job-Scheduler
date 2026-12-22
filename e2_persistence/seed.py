"""Create the database and the demo accounts:  python -m e2_persistence.seed

Safe to run again: users that already exist are reported and left unchanged.
"""
import sqlite3

import config

from .repository import Repository


def main():
    config.ensure_dirs()
    repo = Repository()
    try:
        repo.init()
        for username, password, role in config.SEED_USERS:
            try:
                repo.create_user(username, password, role)
                print(f"created {role}: {username}")
            except sqlite3.IntegrityError:
                # username is UNIQUE, so this just means an earlier run already made the account
                print(f"exists  {role}: {username}")
    finally:
        repo.close()


if __name__ == "__main__":
    main()
