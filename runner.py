import serial
import struct
import numpy as np
import onnxruntime as ort
import time

# --- serial setup ---
SERIAL_PORT = '/dev/serial0' # Or /dev/ttyAMA0 depending on Pi config
BAUD_RATE = 2000000
# Struct formats based on C++ architecture
# < = little-endian, H = uint16 (header), f = float32
TX_STRUCT_FORMAT = '<H12f'         # Header + 12 servo commands
RX_STRUCT_FORMAT = '<H3f3f36f'     # Header + 3 ang_vel + 3 grav + 36 history
RX_SIZE = struct.calcsize(RX_STRUCT_FORMAT)

# ONNX model setup
ONNX_MODEL_PATH = "mini_spot_policy.onnx"

# Safe limits to prevent 3D printed parts from snapping
MAX_DEGREE_DELTA = 10.0 # Max degrees a servo can move in one timestep

def main():
    # 1. Initialize Serial
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.01)
    ser.reset_input_buffer()
    
    # 2. Load ONNX Session
    session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    print("Bridge initialized. Waiting for Teensy data...")
    
    last_angles = np.full(12, 90.0) # Assume starting at 90 degrees
    
    while True:
        # 3. Read incoming bytes from Teensy
        if ser.in_waiting >= RX_SIZE:
            
            # Align buffer by looking for 0x55AA (little-endian for AA 55)
            buffer = ser.read(ser.in_waiting)
            idx = buffer.find(b'\xAA\x55')
            
            if idx != -1 and len(buffer) >= idx + RX_SIZE:
                valid_packet = buffer[idx : idx + RX_SIZE]
                
                # Unpack Data
                unpacked_data = struct.unpack(RX_STRUCT_FORMAT, valid_packet)
                ang_vel = np.array(unpacked_data[1:4], dtype=np.float32)
                gravity = np.array(unpacked_data[4:7], dtype=np.float32)
                history = np.array(unpacked_data[7:], dtype=np.float32) # 36 elements
                
                # 4. Construct Command Vector (Hook this up to a joystick later)
                v_cmd = np.array([0.5, 0.0, 0.0], dtype=np.float32) # Move forward at 0.5 m/s
                
                # 5. Build Observation Array (45 Dimensions total)
                obs = np.concatenate([ang_vel, gravity, v_cmd, history])
                obs = np.expand_dims(obs, axis=0) # Add batch dimension: shape (1, 45)
                
                # 6. Run Inference
                # NN outputs actions between [-1, 1]
                raw_actions = session.run(None, {input_name: obs})[0][0] 
                
                # 7. Map Actions to Degrees [0, 180]
                target_angles = ((raw_actions + 1.0) / 2.0) * 180.0
                
                # 8. Apply Action Rate Clipping (Safety Constraint)
                safe_angles = np.clip(target_angles, 
                                      last_angles - MAX_DEGREE_DELTA, 
                                      last_angles + MAX_DEGREE_DELTA)
                
                # Enforce physical hardware limits (e.g., servo shouldn't exceed 0-180)
                safe_angles = np.clip(safe_angles, 0.0, 180.0)
                last_angles = safe_angles
                
                # 9. Pack and Send Commands to Teensy
                # 0x55AA header (Python struct handles endianness automatically)
                packet = struct.pack(TX_STRUCT_FORMAT, 0x55AA, *safe_angles)
                ser.write(packet)
                
if __name__ == '__main__':
    main()