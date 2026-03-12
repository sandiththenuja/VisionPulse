import pickle
import numpy as np
import serial
import time
import sys

# Load models
try:
    with open('models/object_classifier.pkl', 'rb') as f:
        obj_clf = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    print("Error: Models not found. Please train the model first.")
    sys.exit(1)

try:
    ser = serial.Serial('COM7', 115200, timeout=0.01) 
    time.sleep(1) 
    ser.reset_input_buffer() 
except Exception as e:
    print(f"Connection error: {e}")
    sys.exit(1)

print("FAST Live AI Detection Running...")
print("Press Ctrl+C to stop\n")

try:
    while True:
        if ser.in_waiting > 0:
            raw_data = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
            lines = raw_data.strip().split('\r\n')
            
            # Get the very latest line that contains exactly 4 values (3 commas)
            latest_line = None
            for line in reversed(lines):
                if line.count(',') == 3:
                    latest_line = line
                    break
            
            if latest_line:
                try:
                    distances = [float(x) for x in latest_line.split(',')]
                    
                    # AI Processing
                    X = np.array(distances).reshape(1, -1)
                    X_scaled = scaler.transform(X)
                    
                    # Prediction
                    obj_type = obj_clf.predict(X_scaled)[0]
                    obj_conf = obj_clf.predict_proba(X_scaled).max()
                    
                    # Display on a single line to reduce scrolling lag
                    output = f"\r📊 Detection: {obj_type:20} | Conf: {obj_conf:.0%} | Dist: {distances}"
                    sys.stdout.write(output)
                    sys.stdout.flush()
                
                except (ValueError, IndexError):
                    continue

except KeyboardInterrupt:
    print("\n\nStopped")
finally:
    ser.close()