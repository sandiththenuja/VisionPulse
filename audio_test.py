import sys
import os
import time
from datetime import datetime
from collections import deque
import threading

# Suppress warnings
os.environ['LOKY_MAX_CPU_COUNT'] = '1'
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    COLORS = True
except:
    COLORS = False

DATA_FOLDER = "data"
IMAGES_FOLDER = "images"
MODELS_FOLDER = "models"

for folder in [DATA_FOLDER, IMAGES_FOLDER, MODELS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

class Config:
    """Auto-detecting configuration"""
    num_sensors = None  # Auto-detected from first data
    port = None
    enable_graphs = False

class ScalableGraphs:
    """Real-time graphs that adapt to 1-4 sensors"""
    
    def __init__(self, num_sensors, max_points=200):
        self.num_sensors = num_sensors
        self.max_points = max_points
        self.running = True
        
        # Data buffers
        self.lock = threading.Lock()
        self.times = deque(maxlen=max_points)
        self.data = [deque(maxlen=max_points) for _ in range(num_sensors)]
        self.start_time = time.time()
        
        # Layout based on sensor count
        if num_sensors == 1:
            fig_size = (12, 6)
            layout = (1, 1)
        elif num_sensors == 2:
            fig_size = (14, 6)
            layout = (1, 2)
        elif num_sensors == 3:
            fig_size = (14, 9)
            layout = (2, 2)  
        else:  
            fig_size = (14, 9)
            layout = (2, 2)
        
        # Create figure
        plt.ion()
        self.fig, axes_array = plt.subplots(*layout, figsize=fig_size)
        self.fig.canvas.manager.set_window_title(f'{num_sensors}-Sensor Real-Time Monitor')
        
        # Handle axes array shape
        if num_sensors == 1:
            self.axes = [axes_array]
        elif num_sensors == 2:
            self.axes = list(axes_array)
        else:
            self.axes = list(axes_array.flat)
        
        # Sensor names and colors
        sensor_names = ['Front (S1)', 'Right (S2)', 'Back (S3)', 'Left (S4)']
        colors = ['#2196F3', '#4CAF50', '#F44336', '#FF9800']
        
        # Setup each sensor subplot
        self.lines = []
        self.error_scatters = []
        
        for i in range(num_sensors):
            ax = self.axes[i]
            name = sensor_names[i]
            color = colors[i]
            
            ax.set_title(name, fontsize=12, fontweight='bold', color=color)
            ax.set_xlabel('Time (s)', fontsize=9)
            ax.set_ylabel('Distance (cm)', fontsize=9)
            ax.set_ylim(-5, 210)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            line, = ax.plot([], [], color=color, linewidth=2, alpha=0.8)
            scatter = ax.scatter([], [], color='red', marker='x', s=120, 
                               linewidths=3, label='Error', zorder=10)
            
            self.lines.append(line)
            self.error_scatters.append(scatter)
            ax.legend(loc='upper right', fontsize=9)
        
        if num_sensors == 3:
            self.axes[3].set_visible(False)
        
        self.fig.tight_layout(pad=2.0)
        
        self.update_interval = 50 
        self.anim = FuncAnimation(
            self.fig, self._update_plot, interval=self.update_interval,
            blit=False, cache_frame_data=False
        )
    
    def add_data(self, distances):
        """Add sensor data (thread-safe)"""
        with self.lock:
            t = time.time() - self.start_time
            self.times.append(t)
            
            for i in range(self.num_sensors):
                if i < len(distances):
                    d = distances[i]
                    self.data[i].append(d if d is not None else np.nan)
                else:
                    self.data[i].append(np.nan)
    
    def _update_plot(self, frame):
        """Animation callback"""
        if not self.running or len(self.times) < 2:
            return []
        
        with self.lock:
            times_arr = np.array(self.times)
            
            for i in range(self.num_sensors):
                data_arr = np.array(self.data[i])
                line = self.lines[i]
                scatter = self.error_scatters[i]
                
                # Valid vs error data
                valid_mask = (data_arr > 1.5) | np.isnan(data_arr)
                error_mask = (data_arr == 1.0)
                
                # Update line (gaps at errors)
                plot_data = data_arr.copy()
                plot_data[error_mask] = np.nan
                line.set_data(times_arr, plot_data)
                
                # Update error markers
                if error_mask.any():
                    scatter.set_offsets(
                        np.column_stack([times_arr[error_mask], 
                                        data_arr[error_mask]])
                    )
                else:
                    scatter.set_offsets(np.empty((0, 2)))
                
                # Auto-scale X
                ax = self.axes[i]
                if times_arr[-1] > 30:
                    ax.set_xlim(times_arr[-1] - 30, times_arr[-1] + 1)
                else:
                    ax.set_xlim(0, max(times_arr[-1] + 1, 10))
        
        return self.lines + self.error_scatters
    
    def close(self):
        """Clean shutdown"""
        self.running = False
        try:
            plt.close(self.fig)
        except:
            pass


class ScalableSensorReader:
    """Bluetooth reader that auto-detects 1-4 sensors"""
    
    def __init__(self, port, baudrate=9600):
        self.port = port
        self.baudrate = baudrate
        self.conn = None
        self.num_sensors = None  
    
    def connect(self):
        """Connect and detect sensor count"""
        try:
            import serial
            self.conn = serial.Serial(self.port, self.baudrate, timeout=1)
            time.sleep(2)
            
            # Wait for READY
            deadline = time.time() + 10
            while time.time() < deadline:
                if self.conn.in_waiting > 0:
                    line = self.conn.readline().decode('utf-8', errors='ignore').strip()
                    if line == "READY":
                        print("Arduino connected!")
                        
                        # Auto-detect sensor count from first data
                        print("🔍 Detecting number of sensors...")
                        return self._detect_sensor_count()
                time.sleep(0.1)
            
            # No READY but continue
            print("No READY signal, continuing anyway...")
            return self._detect_sensor_count()
            
        except Exception as e:
            print(f"Connection error: {e}")
            return False
    
    def _detect_sensor_count(self):
        """Auto-detect number of sensors from data"""
        attempts = 0
        max_attempts = 20
        
        while attempts < max_attempts:
            if self.conn.in_waiting > 0:
                raw = self.conn.readline().decode('utf-8', errors='ignore').strip()
                
                if raw and ',' in raw or (raw and raw.replace('.', '').replace('-', '').isdigit()):
                    tokens = raw.split(',') if ',' in raw else [raw]
                    
                    # Try to parse as floats
                    try:
                        values = [float(t) for t in tokens]
                        self.num_sensors = len(values)
                        
                        print(f"Detected {self.num_sensors} sensor(s)!")
                        print(f"   First reading: {values}")
                        return True
                    except:
                        pass
            
            attempts += 1
            time.sleep(0.1)
        
        print("Could not auto-detect, defaulting to 1 sensor")
        self.num_sensors = 1
        return True
    
    def read(self):
        """Read sensor data"""
        if not self.conn:
            return None
        
        try:
            if self.conn.in_waiting > 0:
                raw = self.conn.readline().decode('utf-8', errors='ignore').strip()
                
                if not raw:
                    return None
                
                tokens = raw.split(',') if ',' in raw else [raw]
                
                # Must match detected sensor count
                if len(tokens) != self.num_sensors:
                    return None
                
                # Parse distances
                distances = []
                for tok in tokens:
                    try:
                        val = float(tok)
                        if val == 1.0:
                            distances.append(1.0)  # Error marker
                        elif 2 <= val <= 400:
                            distances.append(val)
                        else:
                            distances.append(None)
                    except:
                        distances.append(None)
                
                return distances
        except:
            return None
        
        return None
    
    def close(self):
        """Close connection"""
        if self.conn:
            try:
                self.conn.close()
            except:
                pass


class SimpleAI:
    """Rule-based AI that works with 1-4 sensors"""
    
    def classify_object(self, distances):
        """Classify based on closest distance"""
        valid = [d for d in distances if d and d > 1.5]
        if not valid:
            return "Unknown", 0.5
        
        min_dist = min(valid)
        
        if min_dist < 20:
            return "Hand / Small Object", 0.75
        elif min_dist < 50:
            return "Person / Large Object", 0.75
        elif min_dist < 100:
            return "Furniture / Wall", 0.65
        else:
            return "Background / Room", 0.55
    
    def classify_movement(self, history):
        """Classify movement from history"""
        if len(history) < 3:
            return "static", 0.5
        
        # Extract closest distances from history (each entry is a list)
        recent_distances = []
        for reading in list(history)[-5:]:
            # reading is a list of distances [d1, d2, d3, d4] or [d1] for 1 sensor
            valid = [d for d in reading if d and d > 1.5]
            if valid:
                recent_distances.append(min(valid))  # Use closest sensor
        
        if len(recent_distances) < 2:
            return "static", 0.6
        
        # Calculate velocity
        velocities = [abs(recent_distances[i] - recent_distances[i-1]) 
                     for i in range(1, len(recent_distances))]
        avg_vel = sum(velocities) / len(velocities)
        
        if avg_vel < 2:
            return "static", 0.80
        elif avg_vel < 10:
            return "slow_moving", 0.75
        else:
            return "fast_moving", 0.80

class BeepAlerter:
    """Simple beep alerts that never freeze"""
    
    def __init__(self, cooldown=2.0):
        self.cooldown = cooldown
        self.last_alert = {}
        self.enabled = False
        
        # Check if winsound available (Windows)
        try:
            import winsound
            self.has_winsound = True
            print("🔊 Beep alerts: Available (Windows)")
        except ImportError:
            self.has_winsound = False
            print("🔊 Beep alerts: Terminal bell only")
    
    def alert(self, obj_type, distance, position):
        """Make beep based on distance (non-blocking!)"""
        
        if not self.enabled:
            return
        
        # Ignore background
        if 'Background' in obj_type or 'Room' in obj_type:
            return
        
        # Determine zone
        if distance < 30:
            zone = 'danger'
        elif distance < 60:
            zone = 'warning'
        elif distance < 100:
            zone = 'caution'
        else:
            return
        
        # Check cooldown
        alert_key = f"{zone}_{position}"
        current_time = time.time()
        
        if alert_key in self.last_alert:
            if current_time - self.last_alert[alert_key] < self.cooldown:
                return
        
        self.last_alert[alert_key] = current_time
        
        # Make beep (non-blocking!)
        if self.has_winsound:
            self._windows_beep(zone)
        else:
            self._terminal_bell(zone)
    
    def _windows_beep(self, zone):
        """Windows beep patterns (runs quickly, no blocking!)"""
        import winsound
        
        try:
            if zone == 'danger':
                # Fast triple beep
                winsound.Beep(2000, 80)
                time.sleep(0.03)
                winsound.Beep(2000, 80)
                time.sleep(0.03)
                winsound.Beep(2000, 80)
            elif zone == 'warning':
                # Double beep
                winsound.Beep(1500, 120)
                time.sleep(0.05)
                winsound.Beep(1500, 120)
            else:
                # Single beep
                winsound.Beep(1000, 150)
        except:
            print("\a")  # Fallback to bell
    
    def _terminal_bell(self, zone):
        """Terminal bell (Linux/Mac)"""
        if zone == 'danger':
            print("\a\a\a", end='', flush=True)
        elif zone == 'warning':
            print("\a\a", end='', flush=True)
        else:
            print("\a", end='', flush=True)


def run_live_session(port):
    """Main detection loop with auto-scaling"""
    
    print("\n" + "="*70)
    print("  SCALABLE SENSOR DETECTION")
    print("="*70)
    
    enable_graphs = input("  Enable real-time graphs? (y/n): ").strip().lower() == 'y'
    enable_beeps = input("  Enable beep alerts? (y/n): ").strip().lower() == 'y'
    
    # Connect and detect sensor count
    reader = ScalableSensorReader(port)
    if not reader.connect():
        print("Connection failed!")
        return None
    
    num_sensors = reader.num_sensors
    print(f"\nSystem configured for {num_sensors} sensor(s)")
    
    # Initialize components
    ai = SimpleAI()
    graphs = ScalableGraphs(num_sensors) if enable_graphs else None
    beeper = BeepAlerter(cooldown=2.0)
    beeper.enabled = enable_beeps
    
    if enable_beeps:
        print("\nBeep alerts enabled:")
        print("   Danger (0-30cm):    ♪♪♪ (3 fast beeps)")
        print("   Warning (30-60cm):  ♪♪  (2 medium beeps)")
        print("   Caution (60-100cm): ♪   (1 slow beep)")
    
    # CSV setup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_file = f"{DATA_FOLDER}/sensor_data_{timestamp}.csv"
    
    # Dynamic headers based on sensor count
    headers = ['timestamp']
    for i in range(num_sensors):
        headers.append(f'sensor{i+1}')
    headers.extend(['object_type', 'object_conf', 'movement_type', 'movement_conf'])
    
    pd.DataFrame(columns=headers).to_csv(csv_file, index=False)
    print(f"Logging to: {csv_file}\n")
    
    # Detection state
    csv_buffer = []
    sensor_history = deque(maxlen=15)
    detection_count = 0
    last_display = 0
    
    stats = {'total': 0, 'objects': {}, 'movements': {}}
    
    print("Commands: 'stats' | 'quit'")
    print("Or press Ctrl+C to stop\n")
    print("="*70)
    
    # Command thread
    command_running = True
    def command_listener():
        nonlocal command_running
        while command_running:
            try:
                cmd = input().strip().lower()
                if cmd == 'quit':
                    command_running = False
                elif cmd == 'stats':
                    print(f"\nStats: {stats['total']} detections")
                    print(f"   Objects: {stats['objects']}")
                    print(f"   Movements: {stats['movements']}\n")
            except:
                pass
    
    cmd_thread = threading.Thread(target=command_listener, daemon=True)
    cmd_thread.start()
    
    try:
        # MAIN LOOP
        while command_running:
            distances = reader.read()
            
            if distances:
                # Update graphs
                if graphs:
                    graphs.add_data(distances)
                
                # Update history
                sensor_history.append(distances)
                
                # AI detection
                if len(sensor_history) >= 5:
                    obj_type, obj_conf = ai.classify_object(distances)
                    mov_type, mov_conf = ai.classify_movement(sensor_history)
                    
                    # CSV row
                    row = {'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}
                    for i in range(num_sensors):
                        row[f'sensor{i+1}'] = distances[i] if distances[i] else np.nan
                    row['object_type'] = obj_type
                    row['object_conf'] = obj_conf
                    row['movement_type'] = mov_type
                    row['movement_conf'] = mov_conf
                    
                    csv_buffer.append(row)
                    
                    if len(csv_buffer) >= 10:
                        pd.DataFrame(csv_buffer).to_csv(
                            csv_file, mode='a', header=False, index=False
                        )
                        csv_buffer = []
                    
                    # Stats
                    stats['total'] += 1
                    stats['objects'][obj_type] = stats['objects'].get(obj_type, 0) + 1
                    stats['movements'][mov_type] = stats['movements'].get(mov_type, 0) + 1
                    
                    # Display (throttled)
                    detection_count += 1
                    now = time.time()
                    if now - last_display >= 0.5:
                        last_display = now
                        
                        # Find closest sensor (excluding 1.0 errors)
                        valid = [(i, d) for i, d in enumerate(distances) if d and d > 1.5]
                        if valid:
                            closest_idx, closest_dist = min(valid, key=lambda x: x[1])
                            sensor_names = ["S1", "S2", "S3", "S4"]
                            position_names = ["front", "right", "behind", "left"]
                            
                            # Trigger beep alert (non-blocking!)
                            if enable_beeps:
                                beeper.alert(obj_type, closest_dist, position_names[closest_idx])
                            
                            if COLORS:
                                print(f"{Fore.CYAN}[{detection_count}]{Style.RESET_ALL} "
                                      f"{Fore.GREEN}{obj_type}{Style.RESET_ALL} "
                                      f"({obj_conf:.0%}) | "
                                      f"{Fore.YELLOW}{mov_type}{Style.RESET_ALL} "
                                      f"({mov_conf:.0%}) | "
                                      f"{Fore.MAGENTA}{closest_dist:.1f}cm {sensor_names[closest_idx]}{Style.RESET_ALL}")
                            else:
                                print(f"[{detection_count}] {obj_type} ({obj_conf:.0%}) | "
                                      f"{mov_type} ({mov_conf:.0%}) | "
                                      f"{closest_dist:.1f}cm {sensor_names[closest_idx]}")
            
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        print("\n\nStopping...")
    
    finally:
        command_running = False
        
        if csv_buffer:
            pd.DataFrame(csv_buffer).to_csv(csv_file, mode='a', header=False, index=False)
        
        reader.close()
        if graphs:
            graphs.close()
        
        print(f"\nData saved: {csv_file}")
        print(f"Total detections: {stats['total']}")
    
    return csv_file


def main():
    print()
    print("="*70)
    print("  SCALABLE 1-4 SENSOR DETECTION SYSTEM")
    print("="*70)
    print("  Automatically adapts to your sensor count!")
    print("="*70)
    
    # Check pyserial
    try:
        import serial
    except ImportError:
        print("\nMissing package: pip install pyserial\n")
        sys.exit(1)
    
    # Pick port
    try:
        import serial.tools.list_ports as lp
        ports = lp.comports()
    except:
        ports = []
    
    if ports:
        print("\n📡 Available ports:")
        for i, p in enumerate(ports, 1):
            print(f"  {i}. {p.device} - {p.description}")
        choice = input(f"\nSelect [1-{len(ports)}]: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            port = ports[int(choice)-1].device
        else:
            port = input("Enter port: ").strip() or "COM7"
    else:
        port = input("\nEnter port (COM7): ").strip() or "COM7"
    
    print(f"\nUsing port: {port}")
    
    # Run
    csv_file = run_live_session(port)
    
    print("\nSession complete!\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted\n")
        sys.exit(0)