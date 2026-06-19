#include <Wire.h>
#include <Adafruit_BNO08x.h>
#include <Servo.h>

// --- Hardware Definitions ---
#define BNO08X_RESET -1
Adafruit_BNO08x bno08x(BNO08X_RESET);
sh2_SensorValue_t sensorValue;

const int NUM_SERVOS = 12;
Servo legs[NUM_SERVOS];
int servoPins[NUM_SERVOS] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}; // Adjust to your wiring

// --- Communication Structs ---
// Must perfectly match the Python struct unpacking!
struct __attribute__((packed)) TxStruct {
  uint16_t header = 0x55AA; // Magic bytes to align serial buffer
  float ang_vel[3];
  float gravity[3];
  float action_history[36]; // a_{t-1}, a_{t-2}, a_{t-3} (12 * 3)
};

struct __attribute__((packed)) RxStruct {
  uint16_t header;
  float commands[12]; // Absolute angles in degrees from Pi
};

TxStruct txData;
RxStruct rxData;

// Action History Buffers
float at_1[12] = {90}; // Default to 90 degrees
float at_2[12] = {90};
float at_3[12] = {90};

void setup() {
  Serial.begin(115200);      // Debugging to PC
  Serial4.begin(115200);    // High-Speed UART to Raspberry Pi (Pins 0 and 1)

  // Initialize Servos
  for (int i = 0; i < NUM_SERVOS; i++) {
    legs[i].attach(servoPins[i]);
    legs[i].write(90); // Default standing position
    at_1[i] = 90; at_2[i] = 90; at_3[i] = 90;
  }

  // Initialize BNO085
  if (!bno08x.begin_I2C()) {
    Serial.println("Failed to find BNO085 chip");
    while (1) { delay(10); }
  }
  
  // Enable required reports
  bno08x.enableReport(SH2_GYROSCOPE_CALIBRATED, 5000); // 5ms (200Hz)
  bno08x.enableReport(SH2_ROTATION_VECTOR, 5000);
}

void loop() {
  // 1. Read IMU Data
  if (bno08x.wasReset()) {
    bno08x.enableReport(SH2_GYROSCOPE_CALIBRATED, 5000);
    bno08x.enableReport(SH2_ROTATION_VECTOR, 5000);
  }

  if (bno08x.getSensorEvent(&sensorValue)) {
    if (sensorValue.sensorId == SH2_GYROSCOPE_CALIBRATED) {
      txData.ang_vel[0] = sensorValue.un.gyroscope.x;
      txData.ang_vel[1] = sensorValue.un.gyroscope.y;
      txData.ang_vel[2] = sensorValue.un.gyroscope.z;
    }
    
    if (sensorValue.sensorId == SH2_ROTATION_VECTOR) {
      // Extract quaternion
      float qw = sensorValue.un.rotationVector.real;
      float qx = sensorValue.un.rotationVector.i;
      float qy = sensorValue.un.rotationVector.j;
      float qz = sensorValue.un.rotationVector.k;

      // Calculate projected gravity vector from quaternion
      txData.gravity[0] = 2.0 * (qx * qz - qw * qy);
      txData.gravity[1] = 2.0 * (qy * qz + qw * qx);
      txData.gravity[2] = 1.0 - 2.0 * (qx * qx + qy * qy);
    }
  }

  // 2. Populate Action History into TxStruct
  for (int i = 0; i < 12; i++) {
    txData.action_history[i]      = at_1[i];
    txData.action_history[i + 12] = at_2[i];
    txData.action_history[i + 24] = at_3[i];
  }

  // 3. Send Data to Raspberry Pi
  Serial4.write((uint8_t*)&txData, sizeof(TxStruct));

  // 4. Check for Incoming Commands from Pi
  if (Serial4.available() >= sizeof(RxStruct)) {
    
    // Look for alignment header
    uint8_t byte1 = Serial4.read();
    if (byte1 == 0xAA) {
      uint8_t byte2 = Serial4.read();
      if (byte2 == 0x55) {
        // Header found, read the remaining payload
        Serial4.readBytes((char*)&rxData.commands, sizeof(rxData.commands));
        
        // Update Action History
        for (int i = 0; i < 12; i++) {
          at_3[i] = at_2[i];
          at_2[i] = at_1[i];
          at_1[i] = rxData.commands[i]; // Store new command
          
          // Apply to servos
          legs[i].write(rxData.commands[i]);
        }
      }
    }
  }
}