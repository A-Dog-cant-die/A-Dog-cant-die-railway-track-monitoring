Corrugation Database 
Railway Acoustic and Dynamic Dataset for Corrugation Detection Using Onboard 
Measurements 
This dataset contains dynamic and acoustic records obtained on board a train during 
experimental runs between Station 1 and Station 2 (between kilometric position 3.798 and 6.246), 
in both directions. The data was captured as part of the development and validation of an 
automated methodology for detecting railway corrugation based on acoustic and vibration 
signals. 
1. Experimental Design 
The tests were carried out at four speeds: 
- 75 km/h (nominal operating speed) 
- 60 km/h 
- 50 km/h 
- 40 km/h 
The recordings at 75 and 50 km/h were captured on the Station 1 – Station 2 route, while the 
recordings at 60 and 40 km/h were made in the opposite direction (Station 2 – Station 1). This 
configuration allows the impact of speed and direction of travel on the spectral response of the 
signals to be studied. 
Although each run was recorded in a specific travel direction (either Station 1 to Station 2 or the 
reverse), the data included in this dataset has been spatially reordered according to increasing 
kilometric position (from 3.798 to 6.246). This ensures direct spatial comparability across all speed 
profiles and directions. 
2. Instrumentation and Data Acquisition 
The train was instrumented with a data acquisition system (DAS) based on a Raspberry Pi 3B. 
The recorded signals include: 
Variable Quantity Location Technical Specification 
Vertical acceleration 2 Axlebox of each axle 
ICP piezoelectric 
accelerometers KS-76C-100 
(100 mV/g, ±60 g) 
Lateral acceleration 1 Driver cabin Additional piezoelectric 
sensor 
Linear speed 1 Front bogie frame Doppler-based sensor 
GSS15C 
Ambient sound 1 Laptop microphone 48 kHz / 32 bits 
 

- Accelerations and speed were recorded at 4 kHz / 16 bits. 
- Sound was recorded at 48 kHz / 32 bits. 
- Signal conditioning included IEPE modules [M33] and low-pass filters at 10 kHz [M29]. 
3. Kilometric Position Estimation 
The kilometric position was estimated via numerical integration of the speed signal (Vi_Speed). 
This process enabled the assignment of a precise physical location to each sample of dynamic and 
acoustic signals. 
4. File Structure 
Files are provided in MATLAB® `.mat` format. Each file contains the following variables: 
Variable Description 
So_y Recorded sound data inside the train (acoustic signal vector). 
So_t Time vector for the sound signal. 
So_pks Resampled kilometric position for each sound sample. 
Vi_y Matrix of vertical acceleration signals recorded on both bogie axles. 
Vi_Lat Lateral acceleration recorded in the driver cabin. 
Vi_t Time vector for the vibration signals. 
Vi_Speed Linear speed recorded by the Doppler sensor. 
Vi_pks Kilometric position estimated by integrating the speed signal. 
 
Filename convention: 
Run_<Speed>_<Direction>.mat 
Example: Run_75kmh_S1toS2.mat 
5. Dataset Applications 
This dataset can be used for: 
- Evaluating diagnostic methodologies based on acoustic signals. 
- Analyzing the influence of speed and travel direction on noise spectra. 
- Locating track segments is affected by rail corrugation. 
- Validating integration-based position estimation techniques using speed signals. 