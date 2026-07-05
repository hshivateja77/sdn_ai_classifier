import os
import pandas as pd

input_folder = "./"
output_folder = "./csv/"

os.makedirs(output_folder, exist_ok=True)

print("🔄 Converting ARFF → CSV (robust method)\n")

files = [f for f in os.listdir(input_folder) if f.lower().endswith(".arff")]

print(f"📊 Found {len(files)} ARFF files\n")

for file in files:
    try:
        print(f"📂 Processing: {file}")

        file_path = os.path.join(input_folder, file)

        data_started = False
        columns = []
        data = []

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()

                # Skip comments
                if line.startswith("%") or line == "":
                    continue

                # Get column names
                if line.lower().startswith("@attribute"):
                    parts = line.split()
                    if len(parts) >= 2:
                        columns.append(parts[1])

                # Start of data
                elif line.lower().startswith("@data"):
                    data_started = True

                # Read data
                elif data_started:
                    row = line.split(",")
                    data.append(row)

        # Create DataFrame
        df = pd.DataFrame(data, columns=columns)

        # Save CSV
        output_file = os.path.join(
            output_folder,
            file.replace(".arff", ".csv")
        )

        df.to_csv(output_file, index=False)

        print(f"✅ Saved: {output_file}\n")

    except Exception as e:
        print(f"❌ Error in {file}: {e}\n")

print("🎉 Conversion Completed!")
