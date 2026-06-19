#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_BNO08x.h>
#include <Servo.h>

// --- BNO085 IMU Setup ---
#define BNO_RESET -1
Adafruit_BNO08x bno(BNO_RESET);
sh2_SensorValue_t sensorValue;

// --- Servo Setup ---
const int NUM_SERVOS = 12;
Servo legs[NUM_SERVOS];
// --- Pin Mapping ---

// Front Left
#define FL_SHOULDER 11
#define FL_LEG 10
#define FL_FOOT 9

// Front Right
#define FR_SHOULDER 8
#define FR_LEG 7
#define FR_FOOT 6

// Rear Left
#define RL_SHOULDER 5
#define RL_LEG 4
#define RL_FOOT 3

// Rear Right
#define RR_SHOULDER 2
#define RR_LEG 1
#define RR_FOOT 0

int servoPins[NUM_SERVOS] = {FL_SHOULDER, FL_LEG, FL_FOOT,
                            FR_SHOULDER, FR_LEG, FR_FOOT,
                            RL_SHOULDER, RL_LEG, RL_FOOT,
                            RR_SHOULDER, RR_LEG, RR_FOOT};
                            
float INITIAL_POS[NUM_SERVOS] = {0, 90-37.7, 90+60, 
                                0, 90-37.7, 90+60,    
                                0, 90-37.7, 90+60,    
                                0, 90-37.7, 90+60    
                                };
// --- serial ---
#define HW_SERIAL Serial4

struct __attribute__((packed)) TxStruct {
  uint16_t header = 0x55AA; // Magic bytes to align serial buffer
  float ang_vel[3];         // 3D Angular velocity
  float gravity[3];         // 3D Gravity vector
  float action_history[36]; // a_{t-1}, a_{t-2}, a_{t-3} (12 * 3)
};

struct __attribute__((packed)) RxStruct {
  uint16_t header;      // Synchronization/Magic bytes (Must match 0x55AA)
  float commands[12];   // Target angles in degrees sent from policy (raspberry pi)
};

TxStruct txData;
RxStruct rxData;

// --- action history ---
float at_1[12], at_2[12], at_3[12];

void setup() {
    Serial.begin(115200);
    HW_SERIAL.begin(2000000);
    while (!Serial) delay(10);

    // --- servo initialization ---
    for (int i = 0; i < NUM_SERVOS; i++) {
        legs[i].attach(servoPins[i]);
        legs[i].write(INITIAL_POS[i]); // Default standing position
        at_1[i] = INITIAL_POS[i];
        at_2[i] = INITIAL_POS[i];
        at_3[i] = INITIAL_POS[i];
    }

    // --- BNO085 initialization ---
    Serial.println("Adafruit BNO085 test!");

    if (!bno.begin_I2C()) {
        Serial.println("Failed to find BNO085 chip");
        while (1) delay(10);
    }
    
    Serial.println("BNO085 found!");
    setReports();

    Serial.println("Reading events");
    delay(100);
}


void loop() {

    if (bno.wasReset()) {
        Serial.println("BNO085 was reset");
        setReports();
    }
    
    if (bno.getSensorEvent(&sensorValue)) {
        
    

    switch (sensorValue.sensorId) {
        case SH2_GRAVITY:
            txData.gravity[0] = sensorValue.un.gravity.x;
            txData.gravity[1] = sensorValue.un.gravity.y;
            txData.gravity[2] = sensorValue.un.gravity.z;
            break;
        case SH2_GYROSCOPE_CALIBRATED:
            txData.ang_vel[0] = sensorValue.un.gyroscope.x;
            txData.ang_vel[1] = sensorValue.un.gyroscope.y;
            txData.ang_vel[2] = sensorValue.un.gyroscope.z;
            break;
    }
    }
    
    for (int i = 0; i < 12; i++) {
        txData.action_history[i]      = at_1[i];
        txData.action_history[i + 12] = at_2[i];
        txData.action_history[i + 24] = at_3[i];
    }

    // send observations to Raspberry Pi
    to_raspberry(&txData);
    Serial.println("data sent");
    delay(1);
    
    // get commands from Raspberry Pi
    float *commands = from_raspberry(&rxData);
    
    // ONLY update if we received valid data
    if (commands != nullptr) {
        Serial.println("read data");

        // update servo positions
        for(int i = 0; i < 12; i++){
            at_3[i] = at_2[i];
            at_2[i] = at_1[i];
            at_1[i] = commands[i];

            legs[i].write(commands[i]);
        }
    }
}

void setReports(void) {
  Serial.println("Setting desired reports");
  if (!bno.enableReport(SH2_GRAVITY)) {
    Serial.println("Could not enable gravity");
  }
  if (!bno.enableReport(SH2_GYROSCOPE_CALIBRATED)) {
    Serial.println("Could not enable gyroscope");
  }
}

void to_raspberry(const TxStruct *txData){
    HW_SERIAL.write((uint8_t*)txData, sizeof(TxStruct));
}

float* from_raspberry(RxStruct *rxData){
    if(HW_SERIAL.available() < sizeof(RxStruct)) return nullptr;

    uint8_t buffer[sizeof(RxStruct)];
    HW_SERIAL.readBytes((char*)buffer, sizeof(RxStruct));

    // Header check (Remember Little Endian: 0xAA comes first if header is 0x55AA)
    // It's safer to just cast the buffer and check the integer
    RxStruct* temp = (RxStruct*)buffer;
    if(temp->header != 0x55AA) return nullptr; 

    // Copy the valid data into our actual struct
    memcpy(rxData, buffer, sizeof(RxStruct));

    return rxData->commands;
}