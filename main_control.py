import os
import sys
import subprocess

def print_menu():
    print("\n" + "="*70)
    print("  4-SENSOR ULTRASONIC AI SYSTEM - MASTER CONTROL")
    print("="*70)
    print("  1. CHECK SENSORS    - Test hardware connection & real-time values")
    print("  2. DATA ANALYZER    - Visualize and summarize recorded CSV data")
    print("  3. LIVE AI DETECT   - Run real-time object classification")
    print("  4. TRAIN AI MODEL   - Train models using your latest recorded data")
    print("  5. LIVE GRAPH   - Analyze graphs live")
    print("  0. EXIT")
    print("="*70)

def run_script(script_name):
    """Executes the selected Python script in a subprocess"""
    if not os.path.exists(script_name):
        print(f"\nError: {script_name} not found in the current directory.")
        return
    
    print(f"\nLaunching {script_name}...")
    try:
        # Using sys.executable ensures it uses the same Python environment
        subprocess.run([sys.executable, script_name])
    except KeyboardInterrupt:
        print(f"\n Returned to Master Control.")

def main():
    while True:
        print_menu()
        choice = input("\nSelect an option [0-5]: ").strip()
        
        if choice == '1':
            run_script('check_sensors.py')
        elif choice == '2':
            run_script('data_analyzer_4sensors.py')
        elif choice == '3':
            run_script('live_ai_detection.py')
        elif choice == '4':
            run_script('train_models.py')
        elif choice == '5':
            run_script('run.py')
        elif choice == '0':
            print("\nExiting Master Control. Goodbye!")
            break
        else:
            print("\nInvalid selection. Please try again.")

if __name__ == "__main__":
    main()