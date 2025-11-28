"""SQLite database tool for Northwind database access."""

import sqlite3
from typing import Dict, List, Any, Optional
from pathlib import Path


class SQLiteTool:
    """Tool for interacting with the Northwind SQLite database."""

    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path
        self._schema_cache = None

    def get_schema(self) -> str:
        """Get database schema information."""
        if self._schema_cache:
            return self._schema_cache

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get all tables (excluding sqlite internal tables)
        cursor.execute(
            """
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """
        )
        tables = [row[0] for row in cursor.fetchall()]

        schema_parts = ["DATABASE SCHEMA:\n"]

        for table in tables:
            # Get table info - properly quote table names with spaces or special chars
            try:
                cursor.execute(f'PRAGMA table_info("{table}")')
                columns = cursor.fetchall()

                schema_parts.append(f"\nTable: {table}")
                schema_parts.append("Columns:")
                for col in columns:
                    col_id, name, type_, notnull, default, pk = col
                    pk_marker = " (PRIMARY KEY)" if pk else ""
                    schema_parts.append(f"  - {name}: {type_}{pk_marker}")
            except Exception as e:
                schema_parts.append(f"\nTable: {table} (Error reading schema: {e})")

        conn.close()

        self._schema_cache = "\n".join(schema_parts)
        return self._schema_cache

    def execute_query(self, sql: str) -> Dict[str, Any]:
        """
        Execute SQL query and return results.

        Returns:
            Dict with keys: success, data (list of dicts), columns, error, rows_affected
        """
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row  # Access columns by name
            cursor = conn.cursor()

            cursor.execute(sql)

            # Check if it's a SELECT query
            if sql.strip().upper().startswith("SELECT"):
                rows = cursor.fetchall()
                columns = (
                    [desc[0] for desc in cursor.description]
                    if cursor.description
                    else []
                )
                data = [dict(row) for row in rows]

                result = {
                    "success": True,
                    "data": data,
                    "columns": columns,
                    "rows_affected": len(data),
                    "error": None,
                }
            else:
                # INSERT, UPDATE, DELETE, etc.
                conn.commit()
                result = {
                    "success": True,
                    "data": [],
                    "columns": [],
                    "rows_affected": cursor.rowcount,
                    "error": None,
                }

            conn.close()
            return result

        except Exception as e:
            return {
                "success": False,
                "data": [],
                "columns": [],
                "rows_affected": 0,
                "error": str(e),
            }

    def get_tables_used(self, sql: str) -> List[str]:
        """Extract table names mentioned in SQL query."""
        sql_upper = sql.upper()

        # Common Northwind tables
        possible_tables = [
            "Orders",
            "Order Details",
            "Products",
            "Customers",
            "Categories",
            "Suppliers",
            "Employees",
            "orders",
            "order_items",
            "products",
            "customers",  # lowercase views
        ]

        tables_used = []
        for table in possible_tables:
            # Check for table name in various forms
            if table.upper() in sql_upper or f'"{table}"' in sql or f"[{table}]" in sql:
                # Normalize to capitalized versions for citations
                if table.lower() == "order_items":
                    tables_used.append("Order Details")
                elif table.lower() in [
                    "orders",
                    "products",
                    "customers",
                    "categories",
                    "suppliers",
                    "employees",
                ]:
                    tables_used.append(table.capitalize())
                else:
                    tables_used.append(table)

        return list(set(tables_used))  # Remove duplicates
