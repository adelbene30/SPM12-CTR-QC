#!/usr/bin/env python3
"""
generate_qc.py - Generate a self-contained QC viewer for SPM12 CenTauR pipeline outputs.

Produces a single HTML file with all images embedded as base64. No server needed.

Usage:
    python generate_qc.py --source /path/to/pipeline_output
    python generate_qc.py --source /path/to/pipeline_output --output /path/to/qc_report.html
    # Then just open the .html file in a browser.

Dependencies: nibabel, numpy, scipy, Pillow
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import glob
import sys
import numpy as np
import nibabel as nib
from PIL import Image
from scipy.ndimage import binary_dilation, affine_transform


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def find_subject_files(subject_dir):
    """Identify key pipeline output files in a subject directory.

    Returns dict with keys: t1, rpet, roi, ref (and optionally results),
    or None if required files are missing.
    """
    files = {}

    # Resliced PET: r*_coregT1.nii
    rpet = glob.glob(os.path.join(subject_dir, 'r*_coregT1.nii'))
    if len(rpet) != 1:
        return None
    files['rpet'] = rpet[0]

    # T1: infer from c1 segmentation (SPM prepends 'c1' to T1 basename)
    c1 = glob.glob(os.path.join(subject_dir, 'c1*.nii'))
    if len(c1) != 1:
        return None
    t1_basename = os.path.basename(c1[0])[2:]
    t1_path = os.path.join(subject_dir, t1_basename)
    if not os.path.isfile(t1_path):
        return None
    files['t1'] = t1_path

    # Warped ROIs - check wROIs/ subdir first, then root
    wroi_dir = os.path.join(subject_dir, 'wROIs')
    roi_file = None
    ref_file = None
    for search_dir in [wroi_dir, subject_dir]:
        if not os.path.isdir(search_dir) and search_dir == wroi_dir:
            continue
        if roi_file is None:
            f = os.path.join(search_dir, 'wMCALT_CenTauR.nii')
            if os.path.isfile(f):
                roi_file = f
        if ref_file is None:
            f = os.path.join(search_dir, 'wMCALT_voi_CerebGry_tau_2mm.nii')
            if os.path.isfile(f):
                ref_file = f

    if roi_file is None or ref_file is None:
        return None
    files['roi'] = roi_file
    files['ref'] = ref_file

    # Results CSV (optional)
    csv_files = glob.glob(os.path.join(subject_dir, '*_CenTauR_Results.csv'))
    if csv_files:
        files['results'] = csv_files[0]

    return files


# ---------------------------------------------------------------------------
# Volume helpers
# ---------------------------------------------------------------------------

def load_volume(path):
    """Load NIfTI, reorient to closest canonical (RAS+), return (data, affine)."""
    img = nib.load(path)
    img = nib.as_closest_canonical(img)
    return img.get_fdata(), img.affine


def resample_to_target(source_data, source_affine, target_shape, target_affine, order=0):
    """Resample source volume to target voxel grid via affine mapping."""
    src_inv = np.linalg.inv(source_affine)
    mapping = src_inv @ target_affine
    return affine_transform(source_data, mapping[:3, :3], offset=mapping[:3, 3],
                            output_shape=target_shape, order=order,
                            mode='constant', cval=0)


# ---------------------------------------------------------------------------
# Slice extraction and orientation
# ---------------------------------------------------------------------------

def orient_axial(slice_2d):
    """Axial slice -> radiological display (anterior up, L on right). Assumes RAS+."""
    return np.flipud(slice_2d.T)

def orient_coronal(slice_2d):
    """Coronal slice -> display (superior up, L on right). Assumes RAS+."""
    return np.flipud(slice_2d.T)

def orient_sagittal(slice_2d):
    """Sagittal slice -> display (superior up, anterior left). Assumes RAS+."""
    return np.flipud(slice_2d.T)


def get_slice_indices(roi_mask, ref_mask, n_axial=7, n_coronal=5, n_sagittal=5):
    """Choose slice indices using orientation-appropriate masks.

    Axial: one dedicated slice at cerebellar reference peak, remainder across
           cortical ROI extent starting above the cerebellar region.
    Coronal: ROI only (avoids cerebellar ref dragging to posterior).
    Sagittal: ROI only, pulled inward from edges for better cortical coverage.
    """
    roi_only = roi_mask > 0
    ref_only = ref_mask > 0
    shape = roi_mask.shape

    # --- Axial: dedicated cerebellar slice + cortical ROI spread ---
    nz_roi = np.argwhere(roi_only)
    nz_ref = np.argwhere(ref_only)

    if len(nz_roi) == 0 and len(nz_ref) == 0:
        ax = np.linspace(shape[2] * 0.25, shape[2] * 0.75, n_axial).astype(int)
    else:
        ax_slices = []

        # Find the z-slice where the cerebellar reference has the most voxels
        cereb_top_z = 0
        if len(nz_ref) > 0:
            ref_z_counts = np.sum(ref_only, axis=(0, 1))
            cereb_peak_z = int(np.argmax(ref_z_counts))
            cereb_top_z = nz_ref[:, 2].max()
            ax_slices.append(cereb_peak_z)

        # Distribute remaining slices across cortical ROI z-extent,
        # starting above the cerebellar region to avoid overlap
        n_cortical = n_axial - len(ax_slices)
        if len(nz_roi) > 0 and n_cortical > 0:
            roi_min_z = int(nz_roi[:, 2].min())
            roi_max_z = int(nz_roi[:, 2].max())
            # Start cortical slices above the cerebellar reference
            cortical_start = max(roi_min_z, cereb_top_z + 1)
            if cortical_start > roi_max_z:
                cortical_start = roi_min_z  # fallback if ROI is entirely below ref
            pad_z = int(0.05 * (roi_max_z - cortical_start))
            cortical = np.linspace(cortical_start,
                                   min(roi_max_z + pad_z, shape[2] - 1),
                                   n_cortical).astype(int)
            ax_slices.extend(cortical.tolist())

        ax = np.array(sorted(set(ax_slices)))

    # --- Coronal: from ROI only ---
    if len(nz_roi) == 0:
        cor = np.linspace(shape[1] * 0.35, shape[1] * 0.65, n_coronal).astype(int)
    else:
        mins_y, maxs_y = nz_roi[:, 1].min(), nz_roi[:, 1].max()
        pad_y = int(0.05 * (maxs_y - mins_y))
        cor = np.linspace(max(mins_y - pad_y, 0),
                          min(maxs_y + pad_y, shape[1] - 1), n_coronal).astype(int)

    # --- Sagittal: from ROI only, pulled inward for cortical coverage ---
    if len(nz_roi) == 0:
        sag = np.array([shape[0] // 2])
    else:
        mins_x, maxs_x = nz_roi[:, 0].min(), nz_roi[:, 0].max()
        extent = maxs_x - mins_x
        # 20% inward padding to avoid far-lateral slices
        pad_x = int(0.20 * extent)
        sag = np.linspace(mins_x + pad_x, maxs_x - pad_x, n_sagittal).astype(int)

    return ax, cor, sag


# ---------------------------------------------------------------------------
# Image rendering
# ---------------------------------------------------------------------------

def normalize_intensity(data, plow=1, phigh=99):
    """Return (vmin, vmax) from nonzero voxels."""
    vals = data[data > 0]
    if len(vals) == 0:
        return 0.0, 1.0
    return float(np.percentile(vals, plow)), float(np.percentile(vals, phigh))


def apply_pet_colormap(arr_norm):
    """PMOD 'cold' colormap: black -> blue -> cyan -> green -> yellow -> red.
    Input 0-1, returns (H,W,3) uint8."""
    arr_norm = np.nan_to_num(arr_norm, nan=0.0, posinf=1.0, neginf=0.0)
    r = np.zeros_like(arr_norm)
    g = np.zeros_like(arr_norm)
    b = np.zeros_like(arr_norm)

    # 0.00 - 0.20: black to blue
    m = (arr_norm >= 0) & (arr_norm < 0.20)
    t = arr_norm[m] / 0.20
    r[m] = 0;          g[m] = 0;            b[m] = t * 255

    # 0.20 - 0.40: blue to cyan
    m = (arr_norm >= 0.20) & (arr_norm < 0.40)
    t = (arr_norm[m] - 0.20) / 0.20
    r[m] = 0;          g[m] = t * 255;      b[m] = 255

    # 0.40 - 0.60: cyan to green
    m = (arr_norm >= 0.40) & (arr_norm < 0.60)
    t = (arr_norm[m] - 0.40) / 0.20
    r[m] = 0;          g[m] = 255;          b[m] = 255 * (1 - t)

    # 0.60 - 0.80: green to yellow
    m = (arr_norm >= 0.60) & (arr_norm < 0.80)
    t = (arr_norm[m] - 0.60) / 0.20
    r[m] = t * 255;    g[m] = 255;          b[m] = 0

    # 0.80 - 1.00: yellow to red
    m = (arr_norm >= 0.80)
    t = (arr_norm[m] - 0.80) / 0.20
    r[m] = 255;        g[m] = 255 * (1 - t); b[m] = 0

    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def extract_contour(mask_2d):
    """Boolean edge contour of a 2D binary mask."""
    binary = mask_2d > 0
    if not binary.any():
        return binary
    return binary_dilation(binary, iterations=2) ^ binary


def render_slice_pair(t1_2d, pet_2d, roi_2d, ref_2d,
                      t1_vmin, t1_vmax, pet_vmin, pet_vmax, jpeg_quality=85):
    """Render T1 and PET slices with burned-in ROI contours.

    Returns (t1_b64, pet_b64) as base64-encoded JPEG strings.
    """
    # T1 grayscale -> RGB
    t1_norm = np.nan_to_num(np.clip((t1_2d - t1_vmin) / (t1_vmax - t1_vmin + 1e-10), 0, 1))
    t1_rgb = (np.stack([t1_norm] * 3, axis=-1) * 255).astype(np.uint8)

    # PET hot colormap
    pet_norm = np.nan_to_num(np.clip((pet_2d - pet_vmin) / (pet_vmax - pet_vmin + 1e-10), 0, 1))
    pet_rgb = apply_pet_colormap(pet_norm)

    # Burn contours: red = CenTauR ROI, pink = cerebellar reference
    roi_c = extract_contour(roi_2d)
    ref_c = extract_contour(ref_2d)
    for img in [t1_rgb, pet_rgb]:
        img[roi_c] = [255, 0, 0]
        img[ref_c] = [255, 0, 255]

    def to_b64(arr):
        pil = Image.fromarray(arr, 'RGB')
        buf = io.BytesIO()
        pil.save(buf, format='JPEG', quality=jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode('ascii')

    return to_b64(t1_rgb), to_b64(pet_rgb)


# ---------------------------------------------------------------------------
# Per-subject processing
# ---------------------------------------------------------------------------

def process_subject(subject_dir, scan_id, n_axial=7, n_coronal=5, n_sagittal=5,
                    jpeg_quality=85):
    """Generate QC data for one subject. Returns dict for embedding, or None."""
    files = find_subject_files(subject_dir)
    if files is None:
        return None

    # Load volumes
    t1_data, t1_aff = load_volume(files['t1'])
    pet_data, pet_aff = load_volume(files['rpet'])
    roi_data, roi_aff = load_volume(files['roi'])
    ref_data, ref_aff = load_volume(files['ref'])

    # Resample to T1 grid if dimensions differ
    if roi_data.shape != t1_data.shape:
        roi_data = resample_to_target(roi_data, roi_aff, t1_data.shape, t1_aff, order=0)
    if ref_data.shape != t1_data.shape:
        ref_data = resample_to_target(ref_data, ref_aff, t1_data.shape, t1_aff, order=0)
    if pet_data.shape != t1_data.shape:
        pet_data = resample_to_target(pet_data, pet_aff, t1_data.shape, t1_aff, order=1)

    # Intensity ranges
    t1_vmin, t1_vmax = normalize_intensity(t1_data)
    pet_vmin, pet_vmax = normalize_intensity(pet_data)

    # Slice indices from combined ROI extent
    ax_idx, cor_idx, sag_idx = get_slice_indices(roi_data, ref_data, n_axial, n_coronal, n_sagittal)

    slices = {'axial': [], 'coronal': [], 'sagittal': []}

    orient_fn = {'axial': orient_axial, 'coronal': orient_coronal, 'sagittal': orient_sagittal}
    slice_fn = {
        'axial':    lambda d, i: d[:, :, i],
        'coronal':  lambda d, i: d[:, i, :],
        'sagittal': lambda d, i: d[i, :, :],
    }

    for orientation, indices in [('axial', ax_idx), ('coronal', cor_idx), ('sagittal', sag_idx)]:
        ofn = orient_fn[orientation]
        sfn = slice_fn[orientation]
        for idx in indices:
            t1_b64, pet_b64 = render_slice_pair(
                ofn(sfn(t1_data, idx)), ofn(sfn(pet_data, idx)),
                ofn(sfn(roi_data, idx)), ofn(sfn(ref_data, idx)),
                t1_vmin, t1_vmax, pet_vmin, pet_vmax, jpeg_quality,
            )
            slices[orientation].append({'t1': t1_b64, 'pet': pet_b64})

    # Read results CSV
    results = {}
    if 'results' in files:
        try:
            with open(files['results'], 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get('name', '')
                    results[name] = {
                        'SUVR': row.get('SUVR', ''),
                        'Centaur': row.get('Centaur', ''),
                    }
                f.seek(0)
                reader = csv.DictReader(f)
                first = next(reader)
                results['_ref_mean'] = first.get('Tau_Cerebellum_Reference', '')
        except Exception as e:
            print(f'  WARN: could not read results CSV: {e}')

    return {'id': scan_id, 'slices': slices, 'results': results}


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CenTauR QC</title>
<style>
  :root { --bg:#1a1a1e; --sf:#25252b; --bd:#38383f; --tx:#e0e0e4; --dm:#8888a0;
          --ac:#6fa8dc; --ps:#4caf50; --fl:#e53935; --fg:#ff9800; }
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:var(--bg); color:var(--tx); font-family:'Consolas','Fira Code',monospace; font-size:14px; }

  .bar { display:flex; align-items:center; padding:8px 16px; background:var(--sf);
         border-bottom:1px solid var(--bd); flex-wrap:wrap; gap:8px; }

  .subject-id { font-size:18px; font-weight:700; letter-spacing:.5px; }
  .dim { color:var(--dm); font-size:13px; }

  button { font-family:inherit; font-size:13px; padding:5px 12px; border:1px solid var(--bd);
           border-radius:4px; background:var(--sf); color:var(--tx); cursor:pointer; }
  button:hover { background:#333; border-color:var(--ac); }
  button.on { background:#2a3a4a; border-color:var(--ac); }
  .bp { border-color:var(--ps); color:var(--ps); } .bp.on { background:#1b3a1b; }
  .bf { border-color:var(--fl); color:var(--fl); } .bf.on { background:#3a1b1b; }
  .bg { border-color:var(--fg); color:var(--fg); } .bg.on { background:#3a2a10; }

  .k { display:inline-block; padding:0 4px; font-size:11px; color:var(--dm);
       background:#333; border:1px solid var(--bd); border-radius:3px; margin-left:3px; }

  .slices { padding:12px 16px; }
  .orient-label { color:var(--dm); font-size:11px; text-transform:uppercase;
                  letter-spacing:1px; margin:10px 0 4px; }
  .orient-label:first-child { margin-top:0; }
  .row { display:flex; gap:4px; flex-wrap:wrap; }
  .cell { position:relative; background:#000; border:1px solid var(--bd); border-radius:2px; overflow:hidden; }
  .cell img { position:absolute; top:0; left:0; width:100%; height:100%; display:block; }
  .cell .t1 { z-index:1; } .cell .pet { z-index:2; }

  .results { padding:6px 16px; background:var(--sf); border-top:1px solid var(--bd);
             display:flex; gap:20px; flex-wrap:wrap; font-size:13px; }
  .ri .rl { color:var(--dm); } .ri .rv { font-weight:600; }

  .notes textarea { width:100%; max-width:500px; height:28px; background:var(--bg); color:var(--tx);
                    border:1px solid var(--bd); border-radius:4px; padding:5px 8px;
                    font-family:inherit; font-size:13px; resize:vertical; }
  .notes textarea:focus { border-color:var(--ac); outline:none; }
  .notes { padding:6px 16px; background:var(--sf); border-top:1px solid var(--bd); }

  .footer { padding:8px 16px; background:var(--sf); border-top:1px solid var(--bd);
            display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
  .summary { color:var(--dm); font-size:12px; display:flex; gap:10px; }
  .summary .sp { color:var(--ps); } .summary .sf { color:var(--fl); } .summary .sg { color:var(--fg); }
  .btn-export { border-color:var(--ac); color:var(--ac); }

  .legend { display:flex; gap:14px; font-size:12px; color:var(--dm); align-items:center; }
  .lsw { width:14px; height:3px; border-radius:1px; display:inline-block; margin-right:3px; }
  .lsw-r { background:#f00; } .lsw-c { background:#f0f; }

  .filt button.on { border-color:var(--ac); background:#2a3a4a; }

  .grade-indicator { font-size:14px; font-weight:700; letter-spacing:.5px;
    padding:4px 14px; border-radius:4px; border:1px solid var(--bd); }
  .grade-indicator.g-pass { color:var(--ps); border-color:var(--ps); background:#1b3a1b; }
  .grade-indicator.g-fail { color:var(--fl); border-color:var(--fl); background:#3a1b1b; }
  .grade-indicator.g-flag { color:var(--fg); border-color:var(--fg); background:#3a2a10; }
  .grade-indicator.g-none { color:var(--dm); border-color:var(--bd); }

  .modal-bg { display:none; position:fixed; inset:0; background:rgba(0,0,0,.6); z-index:100;
              align-items:center; justify-content:center; }
  .modal-bg.vis { display:flex; }
  .modal { background:var(--sf); border:1px solid var(--bd); border-radius:8px; padding:16px; width:320px; }
  .modal input { width:100%; padding:7px 8px; background:var(--bg); color:var(--tx);
                 border:1px solid var(--bd); border-radius:4px; font-family:inherit; font-size:14px; }
  .modal input:focus { border-color:var(--ac); outline:none; }
  .modal .mh { color:var(--dm); font-size:12px; margin-top:6px; }

  input[type=range] { width:90px; accent-color:var(--ac); }

  .progress-bar-container { width:100%; height:4px; background:var(--bd); }
  .progress-bar-fill { height:100%; background:var(--ac); width:0%; transition:width 0.2s; }
</style>
</head>
<body>

<div class="bar" id="topbar">
  <button class="nav" id="prev" title="Previous (←)">&#9664;</button>
  <span class="subject-id" id="sid">&mdash;</span>
  <button class="nav" id="next" title="Next (→)">&#9654;</button>
  <span class="dim" id="prog"></span>
  <button id="bjump">Jump <span class="k">J</span></button>
  <span style="flex:1"></span>
  <button class="bp" id="bpass">Pass <span class="k">1</span></button>
  <button class="bf" id="bfail">Fail <span class="k">2</span></button>
  <button class="bg" id="bflag">Flag <span class="k">3</span></button>
  <button id="bclear">Clear <span class="k">0</span></button>
</div>

<div class="progress-bar-container"><div class="progress-bar-fill" id="pbar"></div></div>

<div class="bar">
  <label class="dim" style="font-size:12px">Speed</label>
  <input type="range" id="speed" min="1" max="8" step="0.2" value="3.0">
  <button id="bpause">Pause <span class="k">Spc</span></button>
  <div class="legend">
    <span><span class="lsw lsw-r"></span>CenTauR</span>
    <span><span class="lsw lsw-c"></span>Cereb Ref</span>
  </div>
  <span style="flex:1"></span>
  <span class="grade-indicator" id="gindicator">Ungraded</span>
  <span style="flex:1"></span>
  <div class="filt">
    <label class="dim" style="font-size:12px">Show:</label>
    <button class="on" data-f="all">All</button>
    <button data-f="ungraded">Ungraded</button>
    <button data-f="pass">Pass</button>
    <button data-f="fail">Fail</button>
    <button data-f="flag">Flag</button>
  </div>
</div>

<div class="slices" id="slices"></div>
<div class="results" id="results"></div>
<div class="notes"><textarea id="notes" placeholder="Notes (Tab to focus)&#8230;"></textarea></div>

<div class="footer">
  <div class="summary" id="summ"></div>
  <div>
    <span class="dim" style="font-size:12px;margin-right:8px;">Shift+1/2/3 = grade &amp; advance</span>
    <button id="bclearall" style="border-color:#888;color:#888;margin-right:6px;">Clear All</button>
    <button class="btn-export" id="bexport">Export CSV</button>
  </div>
</div>

<div class="modal-bg" id="jmodal">
  <div class="modal">
    <div style="font-weight:600;margin-bottom:8px;">Jump to scan</div>
    <input id="jinput" placeholder="Scan ID or number (1-based)&#8230;">
    <div class="mh">Enter to jump &middot; Escape to cancel</div>
  </div>
</div>

<script>
const DATA = __DATA_PLACEHOLDER__;

(function(){
'use strict';
const $=id=>document.getElementById(id);
const STORAGE_KEY='cqc_'+'__REPORT_ID__';
let all=DATA.scans, subjs=all, ci=0, grades={}, speed=3.0, paused=false, af=null, filter='all';

all.forEach(s=>{grades[s.id]={grade:null,notes:''}});
try{const sv=localStorage.getItem(STORAGE_KEY);if(sv){const p=JSON.parse(sv);Object.keys(p).forEach(k=>{if(grades[k])grades[k]=p[k]})}}catch(e){}

function save(){try{localStorage.setItem(STORAGE_KEY,JSON.stringify(grades))}catch(e){}}

function applyFilter(f){
  filter=f;
  document.querySelectorAll('.filt button').forEach(b=>b.classList.toggle('on',b.dataset.f===f));
  const curId=subjs[ci]?subjs[ci].id:null;
  if(f==='all')subjs=all;
  else if(f==='ungraded')subjs=all.filter(s=>!grades[s.id].grade);
  else subjs=all.filter(s=>grades[s.id].grade===f);
  const ni=subjs.findIndex(s=>s.id===curId);
  ci=ni>=0?ni:0;
  if(subjs.length)show(ci);
  else{$('slices').innerHTML='<div style="padding:40px;color:var(--dm)">No scans match filter.</div>';
    $('sid').textContent='\u2014';$('prog').textContent='0/0 ('+all.length+' total)';$('results').innerHTML='';}
  updateSummary();
}
document.querySelectorAll('.filt button').forEach(b=>b.addEventListener('click',()=>applyFilter(b.dataset.f)));

function show(idx){
  if(!subjs.length)return;
  idx=Math.max(0,Math.min(idx,subjs.length-1));ci=idx;
  const s=subjs[idx];
  $('sid').textContent=s.id;
  $('prog').textContent=(idx+1)+'/'+subjs.length+(subjs.length!==all.length?' ('+all.length+' total)':'');
  $('pbar').style.width=(all.length>1?((all.indexOf(s))/(all.length-1)*100)+'%':'100%');
  $('notes').value=grades[s.id].notes||'';
  updateGradeBtns(s.id);
  buildSlices(s);
  buildResults(s);
  updateSummary();save();
}

function buildSlices(s){
  const c=$('slices');c.innerHTML='';
  ['axial','coronal','sagittal'].forEach(o=>{
    const sl=s.slices[o];if(!sl||!sl.length)return;
    const lbl=document.createElement('div');lbl.className='orient-label';lbl.textContent=o;c.appendChild(lbl);
    const row=document.createElement('div');row.className='row';
    sl.forEach(pair=>{
      const cell=document.createElement('div');cell.className='cell';
      const w=o==='axial'?450:500;cell.style.width=w+'px';cell.style.height=w+'px';
      const t1=new window.Image();t1.className='t1';t1.src='data:image/jpeg;base64,'+pair.t1;
      t1.onload=function(){const a=this.naturalHeight/this.naturalWidth;cell.style.height=Math.round(w*a)+'px'};
      const pet=new window.Image();pet.className='pet';pet.src='data:image/jpeg;base64,'+pair.pet;
      cell.appendChild(t1);cell.appendChild(pet);row.appendChild(cell);
    });
    c.appendChild(row);
  });
}

function buildResults(s){
  const c=$('results');c.innerHTML='';if(!s.results)return;
  if(s.results._ref_mean){mk(c,'Ref Mean',parseFloat(s.results._ref_mean).toFixed(1));}
  ['Universal','MesialTemporal','MetaTemporal','TemporoParietal','Frontal'].forEach(n=>{
    if(!s.results[n])return;const r=s.results[n];
    const sv=r.SUVR?parseFloat(r.SUVR).toFixed(3):'\u2014';
    const cu=r.Centaur?parseFloat(r.Centaur).toFixed(1):'\u2014';
    mk(c,n,sv+' SUVR / '+cu+' CTR');
  });
}
function mk(p,l,v){const d=document.createElement('div');d.className='ri';
  d.innerHTML='<span class="rl">'+l+': </span><span class="rv">'+v+'</span>';p.appendChild(d);}

// Cycling
function startCycle(){
  if(af)cancelAnimationFrame(af);
  const t0=performance.now();
  (function tick(now){
    if(!paused){const op=.5+.5*Math.sin(2*Math.PI*(now-t0)/1000/speed);
      document.querySelectorAll('.pet').forEach(i=>{i.style.opacity=op});}
    af=requestAnimationFrame(tick);
  })(t0);
}
startCycle();

// Grading
function setGrade(g){if(!subjs.length)return;const s=subjs[ci];
  grades[s.id].grade=grades[s.id].grade===g?null:g;updateGradeBtns(s.id);updateSummary();save();}
function updateGradeBtns(id){const g=grades[id]?grades[id].grade:null;
  $('bpass').classList.toggle('on',g==='pass');
  $('bfail').classList.toggle('on',g==='fail');
  $('bflag').classList.toggle('on',g==='flag');
  const gi=$('gindicator');
  gi.className='grade-indicator '+(g?'g-'+g:'g-none');
  gi.textContent=g?g.charAt(0).toUpperCase()+g.slice(1):'Ungraded';}
function updateSummary(){
  const ct={pass:0,fail:0,flag:0,un:0};
  all.forEach(s=>{const g=grades[s.id].grade;if(g)ct[g]++;else ct.un++});
  $('summ').innerHTML='<span class="sp">Pass:'+ct.pass+'</span><span class="sf">Fail:'+ct.fail+'</span>'+
    '<span class="sg">Flag:'+ct.flag+'</span><span>Ungraded:'+ct.un+'</span><span>Total:'+all.length+'</span>';}

function nav(d){if(!subjs.length)return;grades[subjs[ci].id].notes=$('notes').value;
  const n=ci+d;if(n>=0&&n<subjs.length)show(n);}

$('prev').addEventListener('click',()=>nav(-1));
$('next').addEventListener('click',()=>nav(1));
$('bpass').addEventListener('click',()=>setGrade('pass'));
$('bfail').addEventListener('click',()=>setGrade('fail'));
$('bflag').addEventListener('click',()=>setGrade('flag'));
$('bclear').addEventListener('click',()=>{if(!subjs.length)return;
  grades[subjs[ci].id].grade=null;grades[subjs[ci].id].notes='';$('notes').value='';
  updateGradeBtns(subjs[ci].id);updateSummary();save();});
$('bclearall').addEventListener('click',()=>{
  if(!confirm('Clear all grades and notes for '+all.length+' scans?'))return;
  all.forEach(s=>{grades[s.id]={grade:null,notes:''}});
  $('notes').value='';if(subjs.length)updateGradeBtns(subjs[ci].id);updateSummary();save();});
$('speed').addEventListener('input',function(){speed=parseFloat(this.value)});
$('bpause').addEventListener('click',function(){paused=!paused;
  this.innerHTML=(paused?'Play':'Pause')+' <span class="k">Spc</span>';this.classList.toggle('on',paused)});
$('notes').addEventListener('input',function(){if(subjs.length)grades[subjs[ci].id].notes=this.value;save()});

// Export
$('bexport').addEventListener('click',()=>{
  let c='scan_id,grade,notes\n';
  all.forEach(s=>{const g=grades[s.id];c+=s.id+','+(g.grade||'')+',"'+(g.notes||'').replace(/"/g,'""')+'"\n'});
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{type:'text/csv'}));
  a.download='__REPORT_STEM___grades.csv';a.click();});

// Jump
function openJ(){$('jmodal').classList.add('vis');$('jinput').value='';$('jinput').focus();}
function closeJ(){$('jmodal').classList.remove('vis');}
$('bjump').addEventListener('click',openJ);
$('jmodal').addEventListener('click',e=>{if(e.target===$('jmodal'))closeJ()});
$('jinput').addEventListener('keydown',e=>{
  if(e.key==='Escape'){closeJ();return;}
  if(e.key==='Enter'){const v=$('jinput').value.trim();
    const n=parseInt(v,10);if(!isNaN(n)&&n>=1&&n<=subjs.length){show(n-1);closeJ();return;}
    let fi=subjs.findIndex(s=>s.id===v);if(fi<0)fi=subjs.findIndex(s=>s.id.includes(v));
    if(fi>=0){show(fi);closeJ();}
  }});

// Keyboard
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='TEXTAREA'||e.target.tagName==='INPUT'){if(e.key==='Escape'){e.target.blur();closeJ();}return;}
  switch(e.key){
    case'ArrowLeft':e.preventDefault();nav(-1);break;
    case'ArrowRight':e.preventDefault();nav(1);break;
    case'1':setGrade('pass');break;case'2':setGrade('fail');break;case'3':setGrade('flag');break;
    case'0':$('bclear').click();break;
    case' ':e.preventDefault();$('bpause').click();break;
    case'j':case'J':e.preventDefault();openJ();break;
    case'Tab':e.preventDefault();$('notes').focus();break;
    case'Escape':closeJ();break;
    case'!':setGrade('pass');nav(1);break;
    case'@':setGrade('fail');nav(1);break;
    case'#':setGrade('flag');nav(1);break;
  }});

if(subjs.length){
  // Resume at earliest ungraded scan
  const firstUngraded=subjs.findIndex(s=>!grades[s.id].grade);
  show(firstUngraded>=0?firstUngraded:0);
}
})();
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Generate a self-contained QC viewer for SPM12 CenTauR outputs.',
        epilog='Output is a single HTML file. Open it in any browser.'
    )
    parser.add_argument('--source', required=True,
                        help='Parent directory containing per-scan output folders.')
    parser.add_argument('--output', default=None,
                        help='Output path with .html extension. If omitted, saves '
                             'QC_report.html in the --source directory.')
    parser.add_argument('--n_axial', type=int, default=7,
                        help='Axial slices per scan (default: 7).')
    parser.add_argument('--n_coronal', type=int, default=5,
                        help='Coronal slices per scan (default: 5).')
    parser.add_argument('--n_sagittal', type=int, default=5,
                        help='Sagittal slices per scan (default: 5).')
    parser.add_argument('--jpeg_quality', type=int, default=85,
                        help='JPEG quality for slice images (default: 85).')
    args = parser.parse_args()

    input_dir = os.path.abspath(args.source)

    # Discover subject directories
    subject_dirs = sorted([
        d for d in glob.glob(os.path.join(input_dir, '*'))
        if os.path.isdir(d) and glob.glob(os.path.join(d, 'r*_coregT1.nii'))
    ])

    if not subject_dirs:
        print(f'No scan directories found in {input_dir}')
        sys.exit(1)

    print(f'Found {len(subject_dirs)} scan directories')

    subjects = []
    for i, sd in enumerate(subject_dirs):
        sid = os.path.basename(sd)
        print(f'  [{i+1}/{len(subject_dirs)}] {sid}', end='', flush=True)
        entry = process_subject(sd, sid, args.n_axial, args.n_coronal, args.n_sagittal,
                                args.jpeg_quality)
        if entry is not None:
            subjects.append(entry)
            print(' done')
        else:
            print(' SKIPPED')

    if not subjects:
        print('No scans processed successfully.')
        sys.exit(1)

    # Resolve output path
    if args.output is None:
        output_path = os.path.join(input_dir, 'QC_report.html')
    else:
        output_path = os.path.abspath(args.output)
        stem, ext = os.path.splitext(output_path)
        if ext.lower() == '.html':
            pass  # correct extension
        elif ext == '':
            output_path = stem + '.html'
            print(f'NOTE: No extension provided, using {os.path.basename(output_path)}')
        else:
            # Check for likely .html typos (any extension containing most html chars)
            ext_chars = set(ext.lower().strip('.'))
            html_chars = set('html')
            if ext_chars & html_chars and len(ext) <= 6:
                print(f'NOTE: "{ext}" looks like a typo for .html, correcting to .html')
            else:
                print(f'NOTE: Replacing extension "{ext}" with .html')
            output_path = stem + '.html'

    # Build HTML
    report_stem = os.path.splitext(os.path.basename(output_path))[0]
    # Unique ID per dataset so localStorage doesn't collide across reports
    scan_ids_str = ','.join(sorted(s['id'] for s in subjects))
    report_id = report_stem + '_' + hashlib.md5(scan_ids_str.encode()).hexdigest()[:8]
    print(f'\nWriting HTML ({len(subjects)} scans)...')
    data_json = json.dumps({'scans': subjects}, separators=(',', ':'))
    html = VIEWER_HTML.replace('__DATA_PLACEHOLDER__', data_json)
    html = html.replace('__REPORT_STEM__', report_stem)
    html = html.replace('__REPORT_ID__', report_id)

    with open(output_path, 'w') as f:
        f.write(html)

    fsize_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f'Done: {output_path} ({fsize_mb:.1f} MB)')


if __name__ == '__main__':
    main()