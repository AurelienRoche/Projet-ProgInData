import nbformat
from pathlib import Path

NOTEBOOK_DIR = Path("notebooks")

notebook_files = [
    "01_data_exploration.ipynb",
    "02_grouping_analysis.ipynb",
    "03_frequent_patterns.ipynb",
    "04_temporal_analysis.ipynb",
    "05_spatial_analysis.ipynb"
]

# Create the final notebook
final_notebook = nbformat.v4.new_notebook()

# Add project introduction
final_notebook.cells.append(
    nbformat.v4.new_markdown_cell(
        "# Ultramarathon Data Analysis\n\n"
        "Programming for Data Science - Final Project\n\n"
        "Dataset: Two Centuries of Ultra-Marathon Races\n\n"
        "Team members: [Complete names]\n\n"
        "GitHub: https://github.com/AurelienRoche/Projet-ProgInData"
    )
)

# Merge all notebooks
for filename in notebook_files:

    path = NOTEBOOK_DIR / filename

    notebook = nbformat.read(path, as_version=4)

    final_notebook.cells.extend(notebook.cells)

    print(f"Merged: {filename}")

# Keep the original kernel configuration
final_notebook.metadata = notebook.metadata.copy()

# Save the final notebook
output_path = NOTEBOOK_DIR / "Roche_notebook.ipynb"

nbformat.write(final_notebook, output_path)

print("\nFinal notebook created:", output_path)
print("Total number of cells:", len(final_notebook.cells))