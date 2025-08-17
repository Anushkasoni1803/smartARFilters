import os
import glob
import pandas as pd

def read_pts(file_path):
    with open(file_path, 'r') as f:
        # Skip the header (first 3 lines) and the last line
        lines = f.readlines()[3:-1]
        points = [list(map(float, line.strip().split())) for line in lines]
    return points

def convert_all_pts(input_dir, output_csv):
    all_data = []
    pts_files = glob.glob(os.path.join(input_dir, "*.pts"))
    if not pts_files:
        print("No .pts files found in the directory.")
        return
    for pts_file in pts_files:
        img_name = os.path.basename(pts_file).replace(".pts", ".jpg")
        points = read_pts(pts_file)
        flat = [coord for point in points for coord in point]
        all_data.append([img_name] + flat)
    df = pd.DataFrame(all_data)
    df.to_csv(output_csv, index=False, header=False)
    print(f"Saved annotations to {output_csv}")

if __name__ == "__main__":
    input_dir = "data/images"
    os.makedirs("data/annotations", exist_ok=True)
    convert_all_pts(input_dir, "data/annotations/landmarks.csv")
