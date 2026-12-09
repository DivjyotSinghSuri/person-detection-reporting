import json
import argparse
import sys

def load_detections(file_path):
    """Load detection data from a JSON file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def generate_report(data, threshold=0.50):
    """Calculate frame-wise and total person detection counts."""
    frame_counts = {}
    
    for frame in data:
      frame_number = frame["frame"]
      count = 0
      
      for detection in frame["detections"]:
        if detection["label"] == "person" and detection["confidence"] >= threshold:
          count = count + 1
      
      frame_counts[frame_number] = count

    total = sum(frame_counts.values())

    highest_frame = None
    highest_count = -1

    for frame, count in frame_counts.items():
      if count > highest_count or (count == highest_count and frame < highest_frame):
        highest_frame = frame
        highest_count = count
        
    return frame_counts, total, highest_frame


def main():
  """Parse command-line arguments and display the report."""
  parser = argparse.ArgumentParser(
    description="Generate a frame-wise person detection report")
  
  parser.add_argument("file_path", type=str)
  parser.add_argument("--threshold", type=float, default=0.50)
  args = parser.parse_args()

  if not 0 <= args.threshold <= 1:
      parser.error("Threshold must be between 0 and 1.")


  try:
      data = load_detections(args.file_path)

  except FileNotFoundError:
      print(f"Error: File not found: {args.file_path}", file=sys.stderr)
      sys.exit(1)
      
  except json.JSONDecodeError:
      print("Error: Invalid JSON file.", file=sys.stderr)
      sys.exit(1)

  frame_counts, total, highest_frame = generate_report(data, args.threshold)



  print(f"Confidence threshold: {args.threshold:.2f}")
  print("-" * 35)

  for frame in sorted(frame_counts):
      print(f"Frame {frame}: {frame_counts[frame]}")

  print("-" * 35)
  print(f"Total people: {total}")
  print(f"Highest-count frame: {highest_frame}")

if __name__ == "__main__":
    main()