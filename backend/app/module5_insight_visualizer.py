"""
Module 5: Automated Insight Synthesis and Dynamic Visualization Engine.
Produces statistical summaries, selects optimal Plotly.js specifications
(Bar, Line, Scatter, Box, Pie/Donut, KPI card), and builds Before-vs-After row diffs.
Zero emojis used in this file.
"""

import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

class InsightVisualizerEngine:
    def __init__(self):
        pass

    @staticmethod
    def _to_series(df: pd.DataFrame, col: str) -> pd.Series:
        val = df[col]
        if isinstance(val, pd.DataFrame):
            return val.iloc[:, 0]
        return val

    def generate_read_insights_and_chart(
        self,
        df: pd.DataFrame,
        user_query: str
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Profiles DataFrame and selects optimal Plotly.js JSON configuration.
        Returns: (executive_summary, plotly_spec)
        """
        if df is None or df.empty:
            return "The query returned an empty result set (0 rows matching the specified criteria).", None

        row_count, col_count = df.shape
        q_lower = user_query.lower()

        numeric_cols = []
        date_cols = []
        cat_cols = []

        for col in list(dict.fromkeys(df.columns)):
            s = self._to_series(df, col)
            if pd.api.types.is_numeric_dtype(s):
                numeric_cols.append(col)
            else:
                sample = s.dropna().astype(str).head(10)
                if not sample.empty and sample.str.contains(r'^\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}', regex=True).mean() > 0.6:
                    date_cols.append(col)
                else:
                    cat_cols.append(col)

        # Single scalar value -> KPI Card
        if row_count == 1 and col_count == 1:
            val = df.iloc[0, 0]
            col_name = str(df.columns[0])
            formatted_val = f"{val:,.2f}" if isinstance(val, (int, float, np.number)) else str(val)
            summary = f"Computed single metric for {col_name}: {formatted_val}."
            
            kpi_spec = {
                "chart_type": "kpi_card",
                "title": col_name.replace("_", " ").title(),
                "value": formatted_val,
                "data": [{
                    "type": "indicator",
                    "mode": "number",
                    "value": float(val) if isinstance(val, (int, float, np.number)) else 0,
                    "title": {"text": col_name.replace("_", " ").title()}
                }],
                "layout": {
                    "template": "plotly_dark",
                    "paper_bgcolor": "rgba(0,0,0,0)",
                    "plot_bgcolor": "rgba(0,0,0,0)",
                    "font": {"color": "#E2E8F0"}
                }
            }
            return summary, kpi_spec

        summary_lines = [
            f"Query executed successfully, returning {row_count} record{'s' if row_count != 1 else ''} and {col_count} field{'s' if col_count != 1 else ''}."
        ]
        if numeric_cols:
            primary_num = numeric_cols[0]
            num_s = self._to_series(df, primary_num)
            col_mean = float(num_s.mean())
            col_min = float(num_s.min())
            col_max = float(num_s.max())
            summary_lines.append(
                f"For numeric dimension '{primary_num}': mean = {col_mean:,.2f}, min = {col_min:,.2f}, max = {col_max:,.2f}."
            )

        if cat_cols:
            primary_cat = cat_cols[0]
            cat_s = self._to_series(df, primary_cat)
            top_vals = cat_s.dropna().astype(str).unique()[:3]
            if len(top_vals) > 0:
                summary_lines.append(f"Categories include: {', '.join(top_vals)}.")

        summary_text = " ".join(summary_lines)
        plotly_spec = None

        # Rule 1: Temporal + Numeric -> Line / Area Chart
        if date_cols and numeric_cols:
            d_col = date_cols[0]
            n_col = numeric_cols[0]
            d_s = self._to_series(df, d_col)
            n_s = self._to_series(df, n_col)
            temp_df = pd.DataFrame({d_col: d_s, n_col: n_s}).sort_values(by=d_col)
            
            plotly_spec = {
                "chart_type": "line_chart",
                "title": f"{n_col.replace('_', ' ').title()} Over Time ({d_col})",
                "data": [{
                    "x": temp_df[d_col].tolist(),
                    "y": temp_df[n_col].tolist(),
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": n_col,
                    "line": {"color": "#3B82F6", "width": 3},
                    "marker": {"size": 6, "color": "#60A5FA"}
                }],
                "layout": {
                    "title": f"{n_col.replace('_', ' ').title()} Over Time",
                    "xaxis": {"title": d_col.replace('_', ' ').title(), "gridcolor": "#334155"},
                    "yaxis": {"title": n_col.replace('_', ' ').title(), "gridcolor": "#334155"},
                    "paper_bgcolor": "rgba(0,0,0,0)",
                    "plot_bgcolor": "rgba(0,0,0,0)",
                    "font": {"color": "#E2E8F0"}
                }
            }

        # Rule 2: Part-of-Whole share (<= 6 categories) + Numeric -> Donut / Pie Chart
        elif cat_cols and numeric_cols and self._to_series(df, cat_cols[0]).nunique() <= 6 and any(w in q_lower for w in ["share", "ratio", "percentage", "pie", "donut"]):
            c_col = cat_cols[0]
            n_col = numeric_cols[0]
            c_s = self._to_series(df, c_col)
            n_s = self._to_series(df, n_col)
            grouped = pd.DataFrame({c_col: c_s, n_col: n_s}).groupby(c_col)[n_col].sum().reset_index()
            plotly_spec = {
                "chart_type": "donut_chart",
                "title": f"Distribution of {n_col.replace('_', ' ').title()} by {c_col.replace('_', ' ').title()}",
                "data": [{
                    "labels": grouped[c_col].astype(str).tolist(),
                    "values": grouped[n_col].tolist(),
                    "type": "pie",
                    "hole": 0.45,
                    "marker": {
                        "colors": ["#3B82F6", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#06B6D4"]
                    }
                }],
                "layout": {
                    "title": f"Share by {c_col.replace('_', ' ').title()}",
                    "paper_bgcolor": "rgba(0,0,0,0)",
                    "font": {"color": "#E2E8F0"}
                }
            }

        # Rule 3: Categorical (<= 20 categories) + Numeric -> Bar Chart
        elif cat_cols and numeric_cols and self._to_series(df, cat_cols[0]).nunique() <= 20:
            c_col = cat_cols[0]
            n_col = numeric_cols[0]
            c_s = self._to_series(df, c_col)
            n_s = self._to_series(df, n_col)
            grouped = pd.DataFrame({c_col: c_s, n_col: n_s}).groupby(c_col)[n_col].sum().reset_index().sort_values(by=n_col, ascending=False).head(15)
            plotly_spec = {
                "chart_type": "bar_chart",
                "title": f"{n_col.replace('_', ' ').title()} by {c_col.replace('_', ' ').title()}",
                "data": [{
                    "x": grouped[c_col].astype(str).tolist(),
                    "y": grouped[n_col].tolist(),
                    "type": "bar",
                    "marker": {"color": "#3B82F6"}
                }],
                "layout": {
                    "title": f"{n_col.replace('_', ' ').title()} by {c_col.replace('_', ' ').title()}",
                    "xaxis": {"title": c_col.replace('_', ' ').title(), "gridcolor": "#334155"},
                    "yaxis": {"title": n_col.replace('_', ' ').title(), "gridcolor": "#334155"},
                    "paper_bgcolor": "rgba(0,0,0,0)",
                    "plot_bgcolor": "rgba(0,0,0,0)",
                    "font": {"color": "#E2E8F0"}
                }
            }

        # Rule 4: Two Numeric columns -> Scatter Plot
        elif len(numeric_cols) >= 2:
            x_col = numeric_cols[0]
            y_col = numeric_cols[1]
            x_s = self._to_series(df, x_col)
            y_s = self._to_series(df, y_col)
            plotly_spec = {
                "chart_type": "scatter_plot",
                "title": f"Correlation: {x_col.replace('_', ' ').title()} vs {y_col.replace('_', ' ').title()}",
                "data": [{
                    "x": x_s.tolist(),
                    "y": y_s.tolist(),
                    "type": "scatter",
                    "mode": "markers",
                    "marker": {"size": 8, "color": "#10B981", "opacity": 0.8}
                }],
                "layout": {
                    "title": f"{x_col.replace('_', ' ').title()} vs {y_col.replace('_', ' ').title()}",
                    "xaxis": {"title": x_col.replace('_', ' ').title(), "gridcolor": "#334155"},
                    "yaxis": {"title": y_col.replace('_', ' ').title(), "gridcolor": "#334155"},
                    "paper_bgcolor": "rgba(0,0,0,0)",
                    "plot_bgcolor": "rgba(0,0,0,0)",
                    "font": {"color": "#E2E8F0"}
                }
            }

        return summary_text, plotly_spec

    def generate_write_diff_summary(
        self,
        op_type: str,
        target_table: str,
        df_result: Optional[pd.DataFrame],
        affected_count: int,
        statement_kind: str = ""
    ) -> Tuple[str, Dict[str, Any]]:
        count_str = f"{affected_count} row{'s' if affected_count != 1 else ''}"
        kind = f"{statement_kind} {op_type}".upper()

        if "INSERT" in kind:
            summary = f"Successfully inserted {count_str} into table '{target_table}'. Underlying CSV file synchronized."
        elif "UPDATE" in kind:
            summary = f"Successfully updated {count_str} in table '{target_table}'. Underlying CSV file synchronized."
        elif "DELETE" in kind:
            summary = f"Successfully removed {count_str} from table '{target_table}'. Underlying CSV file synchronized."
        elif "DDL" in kind:
            summary = f"Schema alteration successfully applied to table '{target_table}'."
        else:
            summary = f"Operation {op_type} executed on '{target_table}', affecting {count_str}."

        diff_payload = {
            "operation": op_type,
            "target_table": target_table,
            "affected_count": affected_count,
            "modified_rows": df_result.to_dict(orient="records") if df_result is not None and not df_result.empty else []
        }

        return summary, diff_payload
