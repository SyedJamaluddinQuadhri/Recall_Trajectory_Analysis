import json

nb_path = "kaggle_notebooks/k1_hidden_states.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    src = "".join(cell.get("source", []))
    if "INSTALL_PACKAGES" in src:
        cell["source"] = [
            "# Cell 2: Install bitsandbytes for 4-bit quantization\n",
            "import subprocess, sys\n",
            "subprocess.check_call([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"-U\", \"bitsandbytes\"])\n",
            "print(\"bitsandbytes installed and ready.\")\n"
        ]
        break

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Updated k1_hidden_states.ipynb Cell 2 successfully.")

