"""
CLI entrypoint: python manage_users.py

Manage login accounts for the web app. Two roles:
  - admin:  can view /results and /dashboard, and submit predictions
  - viewer: read-only (/results, /dashboard); /predict is blocked

There is deliberately no web UI for this -- creating a privilege-bearing
account over HTTP is its own attack surface, so account management stays a
server-side/CLI-only action.

    python manage_users.py create <username> <role>
        (a password is requested with hidden input)
    python manage_users.py create <username> <role> --password <password>
    python manage_users.py list
    python manage_users.py delete <username>
"""
from __future__ import annotations

import argparse
import getpass

from app import auth, database


def cmd_create(args: argparse.Namespace) -> int:
    password = args.password or getpass.getpass("Password: ")
    if not password:
        print("Password cannot be empty.")
        return 1
    try:
        database.init_db()
        database.create_user(args.username, auth.hash_password(password), args.role)
    except database.DatabaseUnavailableError as exc:
        print(f"Could not reach the database: {exc}")
        return 1
    print(f"User '{args.username}' ({args.role}) saved.")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    try:
        users = database.list_users()
    except database.DatabaseUnavailableError as exc:
        print(f"Could not reach the database: {exc}")
        return 1
    if not users:
        print("No users yet. Create one with: python manage_users.py create <username> <role>")
        return 0
    for user in users:
        print(f"  {user['username']} ({user['role']}) -- created {user['created_at']}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    try:
        deleted = database.delete_user(args.username)
    except database.DatabaseUnavailableError as exc:
        print(f"Could not reach the database: {exc}")
        return 1
    if deleted:
        print(f"Deleted '{args.username}'.")
        return 0
    print(f"No user named '{args.username}'.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_create = subparsers.add_parser("create", help="Create a user, or reset an existing one's password/role")
    p_create.add_argument("username")
    p_create.add_argument("role", choices=auth.ROLES)
    p_create.add_argument("--password", default=None, help="Avoid interactive prompt (not recommended)")
    p_create.set_defaults(func=cmd_create)

    p_list = subparsers.add_parser("list", help="List all users")
    p_list.set_defaults(func=cmd_list)

    p_delete = subparsers.add_parser("delete", help="Delete a user")
    p_delete.add_argument("username")
    p_delete.set_defaults(func=cmd_delete)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
