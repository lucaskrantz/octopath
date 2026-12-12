"""The verified T-039 clip catalogue: Tasman Fracture BRUV sites and NOAA Ocean Exploration dives.

Both lists are the supervisor-verified clip set recorded in
``tickets/T-039-acquire-bruv-training-domain.md``. A recording group is one BRUV deployment
(site number, date and time on station) or one NOAA dive: the platforms are deployed and
recovered per site, so two clips from one site are one recording group and two sites are two.
The stereo camera unit IDs in the Tasman filenames are reused across deployments and do not
group clips.
"""

TASMAN_BASE = (
    "https://data.imas.utas.edu.au/attachments/UW_curated_video/"
    "202103_TasFracture/Highlight_Video/"
)
TASMAN_INDEX = TASMAN_BASE
TASMAN_CSV = TASMAN_BASE + "TasFractureAMP_highlight_videos.csv"

# One filename per deployment and timestamp, taken from the immutably dated 2023-07-26 copies.
# The index also holds space-separated and .avi duplicates of several of these; they are skipped.
TASMAN_FILES = [
    "TF_62_1258_1259_1258_2_6.46_whitleyi.mp4",
    "TF_67_282_283_282_53.10_gigas_vs_barbata.mp4",
    "TF_67_282_283_282_99.14_gigas_on_bait.mp4",
    "TF_70_1260_1261_1261_4_5.31_octopus.mp4",
    "TF_83_286_287_286_16.08_octopus.mp4",
    "TF_89_406_407_406_34.02_octopus.mp4",
    "TF_90_1258_1259_1258_1_5.44_octopi_galore.mp4",
    "TF_143_1262_1263_1262_2_8.13_limpreiri.mp4",
    "TF_143_1262_1263_1262_2_8.39_barbata_attack_laticeps_percoides.mp4",
    "TF_161_1258_1259_1258_lineata_percoides_edwardsii_46.45.mp4",
    "TF_166_406_407_406_laticeps_48.43.mp4",
    "TF_170_286_287_286_laticeps_bachus_33.53.mp4",
    "TF_171_1258_1259_1258_laticepsgalore_39.02.mp4",
    "TF_182_406_407_407_lilliei_32.67.mp4",
    "TF_205_1260_1261_1260_antarcticus_37.33.mp4",
    "TF_205_1260_1261_1260_laticeps_48.31.mp4",
    "TF_206_286_287_286_laticeps_32.186.mp4",
    "TF_207_1262_1263_1262_cruciatus_48.mp4",
    "TF_208_1260_1261_1260_crayfishlaticeps_36.12.mp4",
    "TF_210_1258_1259_1258_lilliei_13.05.mp4",
    "TF_210_1258_1259_1258_papillosa_43.51.mp4",
    "TF_211_1260_1261_1260_lineata_42.51.mp4",
    "TF_212_282_283_282_octopus_44.08.mp4",
    "TF_214_1258_1259_1258_antarcticus_45.39.mp4",
    "TF_215_406_407_406_papillosa.mp4",
    "TF_217_1262_1263_1262_edwardsii.mp4",
    "TF_218_1258_1259_1258_antarcticus_15.5.mp4",
]

NOAA_BASE = "https://archive.oceanexplorer.noaa.gov"
NOAA_ITEMS = [
    {
        "asset_id": "bruv-noaa-ex2306-octopus-nursery",
        "recording_group_id": "noaa-ex2306-octopus-nursery",
        "item_page": NOAA_BASE + "/video_playlist/ex2306-octopus-nursery.html",
        "path": "/okeanos/explorations/seascape-alaska/ex2306/gallery/media/"
        "dive12-nursery-1920x1080.mp4",
        "label": "Octopus Nursery: September 5, 2023 (EX2306, Dive 12)",
        "credit": "Video courtesy of NOAA Ocean Exploration, Seascape Alaska 5.",
    },
    {
        "asset_id": "bruv-noaa-ex2301-flapjack-octopus",
        "recording_group_id": "noaa-ex2301-flapjack-octopus",
        "item_page": NOAA_BASE + "/video_playlist/ex2301-dumbo.html",
        "path": "/okeanos/explorations/express/ex2301/gallery/media/ex2301-dive09-dumbo-1280x720.mp4",
        "label": "Flapjack Octopus: April 26, 2023 (EX2301, Dive 9)",
        "credit": "Video courtesy of NOAA Ocean Exploration, EXPRESS: 2023 Shakedown + EXPRESS "
        "West Coast Exploration.",
    },
    {
        "asset_id": "bruv-noaa-ex1603-casper-octopus",
        "recording_group_id": "noaa-ex1603-casper-octopus",
        "item_page": NOAA_BASE + "/video_playlist/best-casper.html",
        "path": "/okeanos/explorations/ex1603/dailyupdates/media/video/dive_1/"
        "EX1603_DIVE01_20160227_OCTOPUS_LOGO.mp4",
        "label": '"Casper" Octopus: February 27, 2016 (EX1603, Dive 1)',
        "credit": "Video courtesy of NOAA Ocean Exploration, 2016 Hohonu Moana.",
    },
    {
        "asset_id": "bruv-noaa-16arctic-dumbo-octopus",
        "recording_group_id": "noaa-16arctic-dumbo-octopus",
        "item_page": NOAA_BASE + "/video_playlist/arctic-dumbo.html",
        "path": "/explorations/16arctic/logs/video/octopus/dumbo_octopus_1280x720.mp4",
        "label": "Dumbo Octopus: July 2016 (2016 Hohonu Moana, Arctic)",
        "credit": "Video courtesy of NOAA Ocean Exploration, 2016 Hohonu Moana.",
    },
    {
        "asset_id": "bruv-noaa-ex2103-octopus-greetings",
        "recording_group_id": "noaa-ex2103-octopus-greetings",
        "item_page": NOAA_BASE + "/video_playlist/ex2103-octopus.html",
        "path": "/okeanos/explorations/ex2103/gallery/media/"
        "EX2103_VID_20210624_DIVE09_OCTOPUS_GREETINGS_Web.mp4",
        "label": "Octopus Greetings: June 24, 2021 (EX2103, Dive 9)",
        "credit": "Video courtesy of NOAA Ocean Exploration, 2021 North Atlantic Stepping Stones.",
    },
]

# Octopus clips visible in the Tasman index that the verified list does not name. Recorded so the
# omission is auditable rather than silent.
TASMAN_NOT_TAKEN = {
    "TF_97_406_407_406_13.49_maculicauda.mp4": "octopus clip absent from the verified T-039 list",
    "TF_161_1258_1259_1258_6_2.28_edwardsii_barbata_percoides.mp4": (
        "same site and timestamp family as the listed TF_161 clip; the verified list names one"
    ),
    "TF_132_1262_1263_1263_1_8.52_school_of_lillei.mp4": (
        "egg-school clip absent from the verified T-039 list"
    ),
}
