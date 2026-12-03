===========================================================================
 DEFORESTATION DETECTION WITH CHANGE MAPPING - HOW TO RUN EVERYTHING
 JMU ISAT Capstone - Agentic AI for Anomalous Event Detection in Earth Imagery
===========================================================================

WHAT THIS PROJECT DOES
----------------------
Finds cleared forest in aerial images using the Excess Green Index
(ExG = 2G - R - B), flags unusually low-vegetation pixels (mean + 2 std dev),
groups them into patches, rates severity by hectares lost, writes alerts
(with Claude AI if an API key is set), scores results against the ground-truth
masks (Precision / Recall / F1 / IoU), and shows everything in a Streamlit
dashboard.

FILES
-----
  config.py            All settings: folder paths, thresholds, Claude model
  download_dataset.py  Downloads the Kaggle dataset (needs a Kaggle API key)
  anomaly_detector.py  Detection: finds image/mask pairs, detects clearcuts
  alert_engine.py      Writes alerts (Claude AI or a plain template)
  run_analysis.py      MAIN SCRIPT - runs the whole pipeline
  dashboard.py         Streamlit website that shows the results
  requirements.txt     Python packages needed
  output/              Created when you run: alerts.csv, alerts.json, maps
  data/                Put the dataset here (NOT in GitHub - too big)


---------------------------------------------------------------------------
 STEP 1 - INSTALL ANACONDA (one time)
---------------------------------------------------------------------------
1. Download and install Anaconda:  https://www.anaconda.com/download
   (Anaconda includes Python, Spyder, and Anaconda Prompt.)
2. After installing, open the Start menu and search "Anaconda Prompt".


---------------------------------------------------------------------------
 STEP 2 - GET THE CODE (one time)
---------------------------------------------------------------------------
Option A - Download ZIP:
  On the GitHub repo page click the green "Code" button -> "Download ZIP",
  then unzip it, e.g. to  C:\Users\<you>\geospatial_anomaly_detection

Option B - Git (in Anaconda Prompt):
  cd %USERPROFILE%
  git clone <repo URL from the green "Code" button>
  cd geospatial_anomaly_detection


---------------------------------------------------------------------------
 STEP 3 - INSTALL THE PYTHON PACKAGES (one time)
---------------------------------------------------------------------------
Open Anaconda Prompt and type:

  cd %USERPROFILE%\geospatial_anomaly_detection
  pip install -r requirements.txt


---------------------------------------------------------------------------
 STEP 4 - GET THE DATASET (one time, ~200 MB)
---------------------------------------------------------------------------
1. Go to:  https://www.kaggle.com/datasets/quadeer15sh/augmented-forest-segmentation
2. Click "Download" (free Kaggle account needed) and unzip it into:

     geospatial_anomaly_detection\data\forest_segmentation\

3. When done, the folders must look exactly like this:

     data\forest_segmentation\Forest Segmented\Forest Segmented\images\   (5,108 *_sat_*.jpg)
     data\forest_segmentation\Forest Segmented\Forest Segmented\masks\    (5,108 *_mask_*.jpg)

   If your folders are different, change DATASET_DIR in config.py.

4. Check it worked - in Anaconda Prompt (inside the project folder):

     python config.py

   It should print  "exists=True"  next to DATASET_DIR.


---------------------------------------------------------------------------
 STEP 5 (OPTIONAL) - TURN ON CLAUDE AI ALERTS
---------------------------------------------------------------------------
Without a key the pipeline still works; alerts just use plain template text.
To get AI-written alerts, get a key at https://console.anthropic.com and in
Anaconda Prompt run (one time, then CLOSE and REOPEN Anaconda Prompt/Spyder):

  setx ANTHROPIC_API_KEY "sk-ant-your-key-here"

Never put the key in the code or commit it to GitHub.
The model used is set in config.py (CLAUDE_MODEL).


---------------------------------------------------------------------------
 STEP 6 - RUN THE ANALYSIS IN SPYDER
---------------------------------------------------------------------------
1. Open Spyder: Start menu -> "Spyder", or in Anaconda Prompt type:  spyder
2. File -> Open -> choose  run_analysis.py  in the project folder.
3. IMPORTANT: make Spyder's working folder the project folder:
   top-right folder box -> pick the geospatial_anomaly_detection folder
   (or Run -> Configuration per file -> "The directory of the file being executed").
4. Press F5 (or the green Run arrow).

What you will see in the Console:
  - "Discovered 5108 image-mask pairs"
  - One line per tile: % deforested, hectares, patches, severity, F1
  - Then saving results and generating alerts

SPEED NOTE: run_analysis.py currently processes only 50 tiles
(line with  analyse_all(max_tiles=50) ). Each tile takes ~20-30 seconds
because it saves picture maps, so 50 tiles is about 20 minutes.
To run all 5,108 tiles change it to  analyse_all()  (this takes many hours).
For a quick test use  analyse_all(max_tiles=5) .

Alternative without Spyder (Anaconda Prompt, inside the project folder):

  python run_analysis.py

Results are written to:
  output\alerts.csv, output\alerts.json, output\detection_maps\


---------------------------------------------------------------------------
 STEP 7 - OPEN THE STREAMLIT DASHBOARD (THE WEBSITE)
---------------------------------------------------------------------------
Run Step 6 first so the output folder has results. Then in Anaconda Prompt:

  cd %USERPROFILE%\geospatial_anomaly_detection
  streamlit run dashboard.py

Your web browser opens automatically at:  http://localhost:8501
(If it does not, open that address yourself.)

The dashboard shows: summary numbers, severity chart, top tiles by hectares
lost, a tile inspector (image, signal, detections, ground-truth comparison),
the alert feed, and accuracy charts. Use the left sidebar to filter.

To stop the dashboard: click in Anaconda Prompt and press Ctrl + C.
After re-running the analysis, refresh the browser page to see new results.


---------------------------------------------------------------------------
 QUICK START (after the one-time setup)
---------------------------------------------------------------------------
  1. Spyder -> open run_analysis.py -> F5           (wait for it to finish)
  2. Anaconda Prompt:
       cd %USERPROFILE%\geospatial_anomaly_detection
       streamlit run dashboard.py
  3. Browser -> http://localhost:8501


---------------------------------------------------------------------------
 TROUBLESHOOTING
---------------------------------------------------------------------------
"Discovered 0 image-mask pairs"
    The dataset folder is wrong. Fix DATASET_DIR in config.py (see Step 4).

"ModuleNotFoundError: No module named ..."
    Run  pip install -r requirements.txt  in Anaconda Prompt.

"'streamlit' is not recognized"
    You are in normal Command Prompt/PowerShell. Use Anaconda Prompt, or run
    python -m streamlit run dashboard.py

Dashboard says no data / is empty
    Run the analysis first (Step 6) so the output folder exists.

Alerts say "no Claude API key set"
    Normal without a key. See Step 5.

Warnings about use_container_width in the Streamlit window
    Harmless deprecation warnings; the dashboard still works.

Port 8501 already in use
    A dashboard is already running. Use it, or close the other Anaconda
    Prompt window, or run:  streamlit run dashboard.py --server.port 8502
