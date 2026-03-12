"""
Career Tools - Tech Career Consultant Bot
==========================================
5 domain-specific tools for tech career guidance:
1. Salary Range Calculator    - Tech role compensation by level and location
2. Skill Gap Analyzer         - Missing skills for target tech role
3. Career Path Mapper         - Roadmap between tech roles
4. Resume ATS Scorer          - Score resume against tech job descriptions
5. Learning Plan Generator    - Personalized upskilling plan for tech skills
"""

import json
import logging
from typing import Any, Optional
from langchain.tools import tool

logger = logging.getLogger("career_bot")


# ─────────────────────────────────────────────
# SALARY DATABASE — Tech Roles Only
# ─────────────────────────────────────────────

SALARY_DB = {
    "software engineer": {
        "junior": {"usa_sf": [130000,160000],"usa_other": [85000,110000],"uk": [55000,75000],"germany": [50000,70000],"canada": [75000,95000],"singapore": [65000,85000],"india": [12000,20000],"kenya": [8000,14000],"nigeria": [6000,11000],"south africa": [15000,25000],"uae": [40000,65000]},
        "mid":   {"usa_sf": [170000,220000],"usa_other": [120000,160000],"uk": [80000,110000],"germany": [70000,95000],"canada": [100000,130000],"singapore": [90000,120000],"india": [20000,35000],"kenya": [14000,24000],"nigeria": [11000,20000],"south africa": [25000,42000],"uae": [65000,100000]},
        "senior":{"usa_sf": [230000,350000],"usa_other": [160000,220000],"uk": [110000,160000],"germany": [90000,130000],"canada": [130000,170000],"singapore": [120000,180000],"india": [35000,60000],"kenya": [24000,40000],"nigeria": [20000,35000],"south africa": [42000,70000],"uae": [100000,150000]},
        "staff": {"usa_sf": [350000,600000],"usa_other": [220000,350000],"uk": [150000,220000],"germany": [120000,180000],"canada": [170000,250000],"singapore": [160000,250000],"india": [55000,90000],"kenya": [40000,65000],"nigeria": [35000,58000],"south africa": [70000,110000],"uae": [150000,220000]},
    },
    "frontend engineer": {
        "junior": {"usa_sf": [115000,145000],"usa_other": [75000,100000],"uk": [48000,68000],"germany": [45000,65000],"canada": [68000,90000],"singapore": [58000,78000],"india": [10000,18000],"kenya": [7000,12000],"nigeria": [5000,10000],"south africa": [13000,22000],"uae": [35000,58000]},
        "mid":   {"usa_sf": [150000,195000],"usa_other": [105000,140000],"uk": [68000,98000],"germany": [62000,88000],"canada": [90000,120000],"singapore": [80000,110000],"india": [17000,30000],"kenya": [12000,20000],"nigeria": [10000,18000],"south africa": [22000,38000],"uae": [58000,90000]},
        "senior":{"usa_sf": [200000,300000],"usa_other": [140000,200000],"uk": [98000,145000],"germany": [88000,125000],"canada": [120000,160000],"singapore": [110000,160000],"india": [30000,55000],"kenya": [20000,35000],"nigeria": [18000,32000],"south africa": [38000,65000],"uae": [90000,135000]},
        "staff": {"usa_sf": [300000,500000],"usa_other": [200000,310000],"uk": [145000,210000],"germany": [125000,175000],"canada": [160000,230000],"singapore": [150000,230000],"india": [50000,85000],"kenya": [35000,58000],"nigeria": [30000,52000],"south africa": [65000,105000],"uae": [135000,200000]},
    },
    "backend engineer": {
        "junior": {"usa_sf": [120000,155000],"usa_other": [80000,108000],"uk": [50000,72000],"germany": [47000,67000],"canada": [70000,92000],"singapore": [60000,82000],"india": [11000,19000],"kenya": [7500,13000],"nigeria": [5500,10500],"south africa": [14000,23000],"uae": [38000,62000]},
        "mid":   {"usa_sf": [158000,210000],"usa_other": [110000,150000],"uk": [72000,105000],"germany": [67000,92000],"canada": [92000,125000],"singapore": [82000,115000],"india": [19000,33000],"kenya": [13000,22000],"nigeria": [10500,19000],"south africa": [23000,40000],"uae": [62000,96000]},
        "senior":{"usa_sf": [215000,330000],"usa_other": [150000,210000],"uk": [105000,155000],"germany": [92000,132000],"canada": [125000,165000],"singapore": [115000,170000],"india": [33000,58000],"kenya": [22000,38000],"nigeria": [19000,34000],"south africa": [40000,68000],"uae": [96000,145000]},
        "staff": {"usa_sf": [330000,560000],"usa_other": [210000,330000],"uk": [155000,215000],"germany": [132000,182000],"canada": [165000,240000],"singapore": [155000,240000],"india": [52000,88000],"kenya": [38000,62000],"nigeria": [32000,55000],"south africa": [68000,108000],"uae": [145000,210000]},
    },
    "full stack engineer": {
        "junior": {"usa_sf": [120000,152000],"usa_other": [80000,105000],"uk": [50000,70000],"germany": [46000,66000],"canada": [70000,92000],"singapore": [60000,80000],"india": [11000,19000],"kenya": [7500,13000],"nigeria": [5500,10500],"south africa": [14000,23000],"uae": [38000,60000]},
        "mid":   {"usa_sf": [155000,205000],"usa_other": [108000,148000],"uk": [70000,102000],"germany": [66000,90000],"canada": [92000,122000],"singapore": [80000,112000],"india": [18000,32000],"kenya": [13000,22000],"nigeria": [10000,18000],"south africa": [23000,40000],"uae": [60000,94000]},
        "senior":{"usa_sf": [210000,320000],"usa_other": [148000,208000],"uk": [102000,152000],"germany": [90000,130000],"canada": [122000,162000],"singapore": [112000,168000],"india": [32000,56000],"kenya": [22000,37000],"nigeria": [18000,33000],"south africa": [40000,66000],"uae": [94000,142000]},
        "staff": {"usa_sf": [320000,540000],"usa_other": [208000,325000],"uk": [152000,212000],"germany": [130000,180000],"canada": [162000,235000],"singapore": [152000,235000],"india": [50000,86000],"kenya": [37000,60000],"nigeria": [31000,53000],"south africa": [66000,106000],"uae": [142000,205000]},
    },
    "data scientist": {
        "junior": {"usa_sf": [95000,125000],"usa_other": [80000,100000],"uk": [45000,65000],"germany": [45000,60000],"canada": [65000,85000],"singapore": [60000,80000],"india": [10000,18000],"kenya": [7000,12000],"nigeria": [5000,10000],"south africa": [12000,20000],"uae": [32000,55000]},
        "mid":   {"usa_sf": [130000,165000],"usa_other": [110000,145000],"uk": [65000,90000],"germany": [65000,85000],"canada": [90000,115000],"singapore": [85000,110000],"india": [18000,30000],"kenya": [12000,20000],"nigeria": [10000,18000],"south africa": [20000,35000],"uae": [55000,85000]},
        "senior":{"usa_sf": [175000,240000],"usa_other": [155000,210000],"uk": [90000,130000],"germany": [90000,120000],"canada": [115000,155000],"singapore": [110000,155000],"india": [30000,50000],"kenya": [20000,34000],"nigeria": [18000,32000],"south africa": [35000,58000],"uae": [85000,130000]},
        "staff": {"usa_sf": [250000,420000],"usa_other": [210000,320000],"uk": [130000,195000],"germany": [120000,170000],"canada": [155000,225000],"singapore": [155000,225000],"india": [50000,85000],"kenya": [34000,56000],"nigeria": [30000,50000],"south africa": [58000,95000],"uae": [130000,195000]},
    },
    "data analyst": {
        "junior": {"usa_sf": [75000,100000],"usa_other": [65000,85000],"uk": [35000,52000],"germany": [40000,55000],"canada": [55000,75000],"singapore": [50000,70000],"india": [8000,14000],"kenya": [5500,10000],"nigeria": [4000,8500],"south africa": [10000,17000],"uae": [28000,48000]},
        "mid":   {"usa_sf": [105000,135000],"usa_other": [85000,115000],"uk": [52000,75000],"germany": [55000,75000],"canada": [75000,100000],"singapore": [70000,95000],"india": [14000,24000],"kenya": [10000,17000],"nigeria": [8500,15000],"south africa": [17000,30000],"uae": [48000,75000]},
        "senior":{"usa_sf": [140000,175000],"usa_other": [110000,150000],"uk": [75000,105000],"germany": [75000,100000],"canada": [100000,130000],"singapore": [95000,130000],"india": [22000,38000],"kenya": [17000,28000],"nigeria": [15000,26000],"south africa": [30000,50000],"uae": [75000,115000]},
        "staff": {"usa_sf": [175000,260000],"usa_other": [150000,210000],"uk": [105000,158000],"germany": [100000,145000],"canada": [130000,185000],"singapore": [130000,185000],"india": [38000,65000],"kenya": [28000,46000],"nigeria": [24000,42000],"south africa": [50000,82000],"uae": [115000,172000]},
    },
    "data engineer": {
        "junior": {"usa_sf": [110000,140000],"usa_other": [85000,108000],"uk": [48000,68000],"germany": [46000,64000],"canada": [72000,94000],"singapore": [62000,84000],"india": [11000,19000],"kenya": [7000,12500],"nigeria": [5500,10500],"south africa": [13000,22000],"uae": [36000,60000]},
        "mid":   {"usa_sf": [145000,188000],"usa_other": [108000,145000],"uk": [68000,98000],"germany": [64000,90000],"canada": [94000,125000],"singapore": [84000,115000],"india": [19000,33000],"kenya": [12500,21000],"nigeria": [10500,18500],"south africa": [22000,38000],"uae": [60000,92000]},
        "senior":{"usa_sf": [190000,280000],"usa_other": [145000,200000],"uk": [98000,145000],"germany": [90000,128000],"canada": [125000,165000],"singapore": [115000,162000],"india": [33000,56000],"kenya": [21000,35000],"nigeria": [18500,33000],"south africa": [38000,64000],"uae": [92000,138000]},
        "staff": {"usa_sf": [280000,460000],"usa_other": [200000,305000],"uk": [145000,208000],"germany": [128000,178000],"canada": [165000,235000],"singapore": [162000,238000],"india": [50000,85000],"kenya": [35000,58000],"nigeria": [31000,52000],"south africa": [64000,104000],"uae": [138000,202000]},
    },
    "ml engineer": {
        "junior": {"usa_sf": [120000,155000],"usa_other": [95000,122000],"uk": [52000,74000],"germany": [50000,70000],"canada": [78000,102000],"singapore": [68000,92000],"india": [13000,22000],"kenya": [8500,14500],"nigeria": [6500,12000],"south africa": [15000,25000],"uae": [42000,68000]},
        "mid":   {"usa_sf": [160000,215000],"usa_other": [122000,162000],"uk": [74000,108000],"germany": [70000,98000],"canada": [102000,136000],"singapore": [92000,125000],"india": [22000,38000],"kenya": [14500,24000],"nigeria": [12000,21000],"south africa": [25000,43000],"uae": [68000,105000]},
        "senior":{"usa_sf": [220000,340000],"usa_other": [162000,225000],"uk": [108000,160000],"germany": [98000,138000],"canada": [136000,178000],"singapore": [125000,180000],"india": [38000,65000],"kenya": [24000,40000],"nigeria": [21000,37000],"south africa": [43000,72000],"uae": [105000,158000]},
        "staff": {"usa_sf": [340000,580000],"usa_other": [225000,345000],"uk": [160000,228000],"germany": [138000,192000],"canada": [178000,255000],"singapore": [175000,255000],"india": [58000,95000],"kenya": [40000,66000],"nigeria": [35000,58000],"south africa": [72000,115000],"uae": [155000,228000]},
    },
    "devops engineer": {
        "junior": {"usa_sf": [110000,142000],"usa_other": [82000,108000],"uk": [48000,68000],"germany": [46000,65000],"canada": [70000,92000],"singapore": [60000,82000],"india": [11000,19000],"kenya": [7000,12500],"nigeria": [5500,10500],"south africa": [13500,23000],"uae": [36000,60000]},
        "mid":   {"usa_sf": [148000,195000],"usa_other": [108000,145000],"uk": [68000,98000],"germany": [65000,90000],"canada": [92000,122000],"singapore": [82000,112000],"india": [19000,33000],"kenya": [12500,21000],"nigeria": [10500,19000],"south africa": [23000,39000],"uae": [60000,92000]},
        "senior":{"usa_sf": [198000,295000],"usa_other": [145000,202000],"uk": [98000,148000],"germany": [90000,128000],"canada": [122000,162000],"singapore": [112000,165000],"india": [33000,56000],"kenya": [21000,35000],"nigeria": [19000,34000],"south africa": [39000,65000],"uae": [92000,140000]},
        "staff": {"usa_sf": [295000,490000],"usa_other": [202000,315000],"uk": [148000,212000],"germany": [128000,180000],"canada": [162000,235000],"singapore": [162000,238000],"india": [52000,88000],"kenya": [35000,58000],"nigeria": [32000,54000],"south africa": [65000,106000],"uae": [140000,205000]},
    },
    "cloud engineer": {
        "junior": {"usa_sf": [112000,145000],"usa_other": [83000,110000],"uk": [48000,70000],"germany": [46000,66000],"canada": [71000,93000],"singapore": [61000,83000],"india": [11000,19500],"kenya": [7200,12800],"nigeria": [5600,10800],"south africa": [14000,23500],"uae": [37000,61000]},
        "mid":   {"usa_sf": [150000,198000],"usa_other": [110000,148000],"uk": [70000,100000],"germany": [66000,92000],"canada": [93000,124000],"singapore": [83000,114000],"india": [19500,34000],"kenya": [12800,21500],"nigeria": [10800,19500],"south africa": [23500,40000],"uae": [61000,94000]},
        "senior":{"usa_sf": [202000,300000],"usa_other": [148000,205000],"uk": [100000,150000],"germany": [92000,130000],"canada": [124000,164000],"singapore": [114000,167000],"india": [34000,57000],"kenya": [21500,36000],"nigeria": [19500,35000],"south africa": [40000,66000],"uae": [94000,142000]},
        "staff": {"usa_sf": [300000,500000],"usa_other": [205000,318000],"uk": [150000,214000],"germany": [130000,182000],"canada": [164000,238000],"singapore": [164000,240000],"india": [53000,89000],"kenya": [36000,59000],"nigeria": [33000,55000],"south africa": [66000,107000],"uae": [142000,208000]},
    },
    "cybersecurity analyst": {
        "junior": {"usa_sf": [90000,115000],"usa_other": [75000,98000],"uk": [40000,60000],"germany": [45000,62000],"canada": [65000,85000],"singapore": [58000,78000],"india": [10000,18000],"kenya": [6500,11500],"nigeria": [5000,9500],"south africa": [12000,20000],"uae": [32000,54000]},
        "mid":   {"usa_sf": [120000,160000],"usa_other": [100000,135000],"uk": [60000,88000],"germany": [65000,90000],"canada": [90000,120000],"singapore": [85000,115000],"india": [18000,30000],"kenya": [11500,19500],"nigeria": [9500,17500],"south africa": [20000,34000],"uae": [54000,84000]},
        "senior":{"usa_sf": [165000,220000],"usa_other": [135000,180000],"uk": [90000,130000],"germany": [90000,125000],"canada": [120000,160000],"singapore": [115000,155000],"india": [28000,48000],"kenya": [19500,32000],"nigeria": [17500,30000],"south africa": [34000,56000],"uae": [84000,128000]},
        "staff": {"usa_sf": [225000,380000],"usa_other": [180000,280000],"uk": [130000,195000],"germany": [125000,175000],"canada": [160000,230000],"singapore": [155000,228000],"india": [45000,78000],"kenya": [32000,52000],"nigeria": [28000,48000],"south africa": [56000,92000],"uae": [128000,192000]},
    },
    "network engineer": {
        "junior": {"usa_sf": [85000,110000],"usa_other": [70000,92000],"uk": [38000,56000],"germany": [42000,60000],"canada": [62000,82000],"singapore": [55000,75000],"india": [9000,16000],"kenya": [6000,11000],"nigeria": [4800,9200],"south africa": [11000,19000],"uae": [30000,50000]},
        "mid":   {"usa_sf": [112000,148000],"usa_other": [92000,125000],"uk": [56000,82000],"germany": [60000,84000],"canada": [82000,112000],"singapore": [75000,105000],"india": [16000,28000],"kenya": [11000,18500],"nigeria": [9200,16500],"south africa": [19000,32000],"uae": [50000,78000]},
        "senior":{"usa_sf": [152000,205000],"usa_other": [125000,168000],"uk": [82000,120000],"germany": [84000,118000],"canada": [112000,150000],"singapore": [105000,145000],"india": [26000,44000],"kenya": [18500,30000],"nigeria": [16500,28000],"south africa": [32000,52000],"uae": [78000,120000]},
        "staff": {"usa_sf": [205000,340000],"usa_other": [168000,258000],"uk": [120000,178000],"germany": [118000,165000],"canada": [150000,215000],"singapore": [145000,210000],"india": [40000,70000],"kenya": [30000,49000],"nigeria": [26000,44000],"south africa": [52000,85000],"uae": [120000,180000]},
    },
    "database administrator": {
        "junior": {"usa_sf": [85000,108000],"usa_other": [70000,90000],"uk": [38000,55000],"germany": [40000,58000],"canada": [62000,80000],"singapore": [54000,74000],"india": [9000,16000],"kenya": [6000,10800],"nigeria": [4700,9000],"south africa": [11000,18500],"uae": [29000,49000]},
        "mid":   {"usa_sf": [112000,145000],"usa_other": [90000,122000],"uk": [55000,80000],"germany": [58000,82000],"canada": [80000,108000],"singapore": [74000,102000],"india": [16000,27000],"kenya": [10800,18000],"nigeria": [9000,16000],"south africa": [18500,31000],"uae": [49000,76000]},
        "senior":{"usa_sf": [148000,200000],"usa_other": [122000,165000],"uk": [80000,118000],"germany": [82000,115000],"canada": [108000,145000],"singapore": [102000,142000],"india": [25000,42000],"kenya": [18000,29500],"nigeria": [16000,27500],"south africa": [31000,51000],"uae": [76000,116000]},
        "staff": {"usa_sf": [200000,330000],"usa_other": [165000,252000],"uk": [118000,175000],"germany": [115000,160000],"canada": [145000,208000],"singapore": [142000,205000],"india": [38000,66000],"kenya": [29500,48000],"nigeria": [25500,43000],"south africa": [51000,83000],"uae": [116000,175000]},
    },
    "qa engineer": {
        "junior": {"usa_sf": [85000,108000],"usa_other": [68000,90000],"uk": [36000,54000],"germany": [38000,56000],"canada": [60000,80000],"singapore": [52000,72000],"india": [8500,15500],"kenya": [5800,10500],"nigeria": [4500,8800],"south africa": [10500,18000],"uae": [28000,47000]},
        "mid":   {"usa_sf": [110000,142000],"usa_other": [90000,120000],"uk": [54000,78000],"germany": [56000,80000],"canada": [80000,106000],"singapore": [72000,100000],"india": [15500,26000],"kenya": [10500,17500],"nigeria": [8800,15500],"south africa": [18000,30000],"uae": [47000,74000]},
        "senior":{"usa_sf": [145000,195000],"usa_other": [120000,162000],"uk": [78000,115000],"germany": [80000,112000],"canada": [106000,142000],"singapore": [100000,138000],"india": [24000,40000],"kenya": [17500,29000],"nigeria": [15500,27000],"south africa": [30000,50000],"uae": [74000,112000]},
        "staff": {"usa_sf": [195000,320000],"usa_other": [162000,248000],"uk": [115000,170000],"germany": [112000,158000],"canada": [142000,202000],"singapore": [138000,200000],"india": [36000,62000],"kenya": [29000,47000],"nigeria": [25000,42000],"south africa": [50000,81000],"uae": [112000,168000]},
    },
    "product manager": {
        "junior": {"usa_sf": [120000,155000],"usa_other": [90000,120000],"uk": [55000,80000],"germany": [55000,75000],"canada": [80000,105000],"singapore": [75000,100000],"india": [15000,25000],"kenya": [9000,15000],"nigeria": [7000,13000],"south africa": [16000,27000],"uae": [38000,64000]},
        "mid":   {"usa_sf": [160000,210000],"usa_other": [125000,165000],"uk": [80000,115000],"germany": [75000,105000],"canada": [110000,145000],"singapore": [100000,140000],"india": [25000,40000],"kenya": [15000,25000],"nigeria": [13000,22000],"south africa": [27000,45000],"uae": [64000,100000]},
        "senior":{"usa_sf": [215000,300000],"usa_other": [165000,220000],"uk": [115000,165000],"germany": [105000,150000],"canada": [145000,190000],"singapore": [140000,195000],"india": [40000,65000],"kenya": [25000,40000],"nigeria": [22000,38000],"south africa": [45000,74000],"uae": [100000,152000]},
        "staff": {"usa_sf": [300000,500000],"usa_other": [220000,340000],"uk": [165000,240000],"germany": [150000,215000],"canada": [190000,270000],"singapore": [195000,275000],"india": [62000,100000],"kenya": [40000,65000],"nigeria": [36000,60000],"south africa": [74000,118000],"uae": [152000,225000]},
    },
    "ux designer": {
        "junior": {"usa_sf": [80000,105000],"usa_other": [65000,88000],"uk": [35000,55000],"germany": [38000,55000],"canada": [60000,80000],"singapore": [52000,72000],"india": [8000,15000],"kenya": [5500,10000],"nigeria": [4200,8500],"south africa": [10000,17000],"uae": [26000,45000]},
        "mid":   {"usa_sf": [110000,148000],"usa_other": [90000,120000],"uk": [55000,80000],"germany": [58000,82000],"canada": [80000,108000],"singapore": [75000,105000],"india": [14000,24000],"kenya": [10000,17000],"nigeria": [8500,15000],"south africa": [17000,29000],"uae": [45000,72000]},
        "senior":{"usa_sf": [150000,210000],"usa_other": [120000,162000],"uk": [80000,118000],"germany": [82000,120000],"canada": [108000,148000],"singapore": [105000,148000],"india": [22000,38000],"kenya": [17000,28000],"nigeria": [15000,26000],"south africa": [29000,49000],"uae": [72000,110000]},
        "staff": {"usa_sf": [210000,345000],"usa_other": [162000,250000],"uk": [118000,175000],"germany": [120000,168000],"canada": [148000,212000],"singapore": [148000,215000],"india": [36000,62000],"kenya": [28000,46000],"nigeria": [24000,42000],"south africa": [49000,80000],"uae": [110000,165000]},
    },
    "solutions architect": {
        "junior": {"usa_sf": [130000,165000],"usa_other": [100000,132000],"uk": [58000,82000],"germany": [56000,78000],"canada": [85000,110000],"singapore": [75000,100000],"india": [14000,24000],"kenya": [9000,15500],"nigeria": [7000,13000],"south africa": [16000,27000],"uae": [42000,68000]},
        "mid":   {"usa_sf": [168000,225000],"usa_other": [132000,175000],"uk": [82000,118000],"germany": [78000,108000],"canada": [110000,148000],"singapore": [100000,138000],"india": [24000,40000],"kenya": [15500,26000],"nigeria": [13000,23000],"south africa": [27000,45000],"uae": [68000,105000]},
        "senior":{"usa_sf": [228000,340000],"usa_other": [175000,238000],"uk": [118000,168000],"germany": [108000,152000],"canada": [148000,195000],"singapore": [138000,192000],"india": [40000,68000],"kenya": [26000,42000],"nigeria": [23000,40000],"south africa": [45000,75000],"uae": [105000,160000]},
        "staff": {"usa_sf": [340000,560000],"usa_other": [238000,360000],"uk": [168000,240000],"germany": [152000,212000],"canada": [195000,278000],"singapore": [192000,278000],"india": [62000,102000],"kenya": [42000,68000],"nigeria": [38000,62000],"south africa": [75000,120000],"uae": [160000,235000]},
    },
    "it support": {
        "junior": {"usa_sf": [55000,72000],"usa_other": [45000,60000],"uk": [25000,38000],"germany": [28000,42000],"canada": [42000,56000],"singapore": [35000,50000],"india": [6000,11000],"kenya": [4000,7500],"nigeria": [3000,6000],"south africa": [7500,13000],"uae": [20000,35000]},
        "mid":   {"usa_sf": [72000,98000],"usa_other": [60000,82000],"uk": [38000,56000],"germany": [42000,60000],"canada": [56000,78000],"singapore": [50000,70000],"india": [11000,19000],"kenya": [7500,13000],"nigeria": [6000,11000],"south africa": [13000,22000],"uae": [35000,56000]},
        "senior":{"usa_sf": [98000,132000],"usa_other": [82000,112000],"uk": [56000,80000],"germany": [60000,84000],"canada": [78000,105000],"singapore": [70000,98000],"india": [18000,30000],"kenya": [13000,21000],"nigeria": [11000,19000],"south africa": [22000,36000],"uae": [56000,86000]},
        "staff": {"usa_sf": [132000,185000],"usa_other": [112000,155000],"uk": [80000,118000],"germany": [84000,118000],"canada": [105000,145000],"singapore": [98000,138000],"india": [28000,48000],"kenya": [21000,34000],"nigeria": [18000,31000],"south africa": [36000,58000],"uae": [86000,130000]},
    },
    "systems administrator": {
        "junior": {"usa_sf": [78000,102000],"usa_other": [65000,86000],"uk": [36000,52000],"germany": [38000,56000],"canada": [58000,78000],"singapore": [50000,70000],"india": [8000,14500],"kenya": [5500,9800],"nigeria": [4200,8200],"south africa": [10000,17000],"uae": [27000,46000]},
        "mid":   {"usa_sf": [102000,135000],"usa_other": [86000,115000],"uk": [52000,76000],"germany": [56000,78000],"canada": [78000,105000],"singapore": [70000,98000],"india": [14500,25000],"kenya": [9800,16500],"nigeria": [8200,14500],"south africa": [17000,29000],"uae": [46000,72000]},
        "senior":{"usa_sf": [138000,185000],"usa_other": [115000,155000],"uk": [76000,112000],"germany": [78000,110000],"canada": [105000,142000],"singapore": [98000,138000],"india": [23000,39000],"kenya": [16500,27000],"nigeria": [14500,25500],"south africa": [29000,48000],"uae": [72000,110000]},
        "staff": {"usa_sf": [185000,305000],"usa_other": [155000,238000],"uk": [112000,166000],"germany": [110000,155000],"canada": [142000,202000],"singapore": [138000,198000],"india": [36000,62000],"kenya": [27000,44000],"nigeria": [24000,41000],"south africa": [48000,78000],"uae": [110000,165000]},
    },
    "tech lead": {
        "junior": {"usa_sf": [155000,195000],"usa_other": [120000,155000],"uk": [68000,95000],"germany": [65000,90000],"canada": [100000,130000],"singapore": [90000,120000],"india": [18000,30000],"kenya": [11000,18500],"nigeria": [9000,16000],"south africa": [19000,32000],"uae": [48000,78000]},
        "mid":   {"usa_sf": [198000,258000],"usa_other": [155000,205000],"uk": [95000,138000],"germany": [90000,126000],"canada": [130000,170000],"singapore": [120000,162000],"india": [30000,50000],"kenya": [18500,30000],"nigeria": [16000,28000],"south africa": [32000,54000],"uae": [78000,120000]},
        "senior":{"usa_sf": [260000,380000],"usa_other": [205000,275000],"uk": [138000,195000],"germany": [126000,175000],"canada": [170000,225000],"singapore": [162000,220000],"india": [50000,82000],"kenya": [30000,49000],"nigeria": [28000,48000],"south africa": [54000,88000],"uae": [120000,178000]},
        "staff": {"usa_sf": [380000,620000],"usa_other": [275000,420000],"uk": [195000,280000],"germany": [175000,248000],"canada": [225000,315000],"singapore": [220000,318000],"india": [75000,122000],"kenya": [49000,80000],"nigeria": [45000,74000],"south africa": [88000,140000],"uae": [178000,260000]},
    },
    "engineering manager": {
        "junior": {"usa_sf": [170000,215000],"usa_other": [135000,175000],"uk": [75000,108000],"germany": [72000,100000],"canada": [112000,148000],"singapore": [100000,135000],"india": [20000,34000],"kenya": [12500,21000],"nigeria": [10000,18000],"south africa": [21000,36000],"uae": [55000,88000]},
        "mid":   {"usa_sf": [218000,285000],"usa_other": [175000,230000],"uk": [108000,155000],"germany": [100000,140000],"canada": [148000,195000],"singapore": [135000,180000],"india": [34000,56000],"kenya": [21000,34000],"nigeria": [18000,32000],"south africa": [36000,60000],"uae": [88000,135000]},
        "senior":{"usa_sf": [288000,420000],"usa_other": [230000,308000],"uk": [155000,218000],"germany": [140000,195000],"canada": [195000,255000],"singapore": [180000,248000],"india": [56000,92000],"kenya": [34000,55000],"nigeria": [32000,54000],"south africa": [60000,98000],"uae": [135000,200000]},
        "staff": {"usa_sf": [420000,680000],"usa_other": [308000,468000],"uk": [218000,312000],"germany": [195000,278000],"canada": [255000,355000],"singapore": [248000,355000],"india": [85000,138000],"kenya": [55000,90000],"nigeria": [50000,82000],"south africa": [98000,158000],"uae": [200000,292000]},
    },
    "blockchain developer": {
        "junior": {"usa_sf": [115000,148000],"usa_other": [88000,115000],"uk": [50000,72000],"germany": [48000,68000],"canada": [75000,98000],"singapore": [65000,88000],"india": [12000,20000],"kenya": [8000,13500],"nigeria": [6000,11500],"south africa": [14000,24000],"uae": [38000,64000]},
        "mid":   {"usa_sf": [152000,205000],"usa_other": [115000,155000],"uk": [72000,105000],"germany": [68000,95000],"canada": [98000,130000],"singapore": [88000,122000],"india": [20000,35000],"kenya": [13500,22500],"nigeria": [11500,20500],"south africa": [24000,41000],"uae": [64000,100000]},
        "senior":{"usa_sf": [208000,315000],"usa_other": [155000,215000],"uk": [105000,155000],"germany": [95000,135000],"canada": [130000,172000],"singapore": [122000,175000],"india": [35000,60000],"kenya": [22500,37000],"nigeria": [20500,36000],"south africa": [41000,68000],"uae": [100000,152000]},
        "staff": {"usa_sf": [315000,530000],"usa_other": [215000,330000],"uk": [155000,222000],"germany": [135000,190000],"canada": [172000,248000],"singapore": [172000,250000],"india": [55000,92000],"kenya": [37000,61000],"nigeria": [34000,57000],"south africa": [68000,110000],"uae": [152000,222000]},
    },
    "mobile developer": {
        "junior": {"usa_sf": [112000,145000],"usa_other": [82000,108000],"uk": [46000,68000],"germany": [44000,64000],"canada": [70000,92000],"singapore": [60000,82000],"india": [10500,18500],"kenya": [7000,12500],"nigeria": [5400,10200],"south africa": [13000,22000],"uae": [36000,60000]},
        "mid":   {"usa_sf": [148000,195000],"usa_other": [108000,145000],"uk": [68000,98000],"germany": [64000,90000],"canada": [92000,122000],"singapore": [82000,112000],"india": [18500,32000],"kenya": [12500,21000],"nigeria": [10200,18500],"south africa": [22000,38000],"uae": [60000,92000]},
        "senior":{"usa_sf": [198000,295000],"usa_other": [145000,202000],"uk": [98000,145000],"germany": [90000,128000],"canada": [122000,162000],"singapore": [112000,162000],"india": [32000,54000],"kenya": [21000,35000],"nigeria": [18500,33000],"south africa": [38000,63000],"uae": [92000,140000]},
        "staff": {"usa_sf": [295000,490000],"usa_other": [202000,312000],"uk": [145000,208000],"germany": [128000,178000],"canada": [162000,232000],"singapore": [158000,235000],"india": [50000,85000],"kenya": [35000,57000],"nigeria": [31000,53000],"south africa": [63000,102000],"uae": [140000,205000]},
    },
    "embedded systems engineer": {
        "junior": {"usa_sf": [95000,125000],"usa_other": [78000,102000],"uk": [42000,62000],"germany": [42000,60000],"canada": [66000,88000],"singapore": [56000,78000],"india": [9500,17000],"kenya": [6500,11500],"nigeria": [5000,9500],"south africa": [12000,20000],"uae": [32000,55000]},
        "mid":   {"usa_sf": [128000,168000],"usa_other": [102000,138000],"uk": [62000,90000],"germany": [60000,85000],"canada": [88000,118000],"singapore": [78000,108000],"india": [17000,29000],"kenya": [11500,19500],"nigeria": [9500,17000],"south africa": [20000,34000],"uae": [55000,86000]},
        "senior":{"usa_sf": [172000,240000],"usa_other": [138000,188000],"uk": [90000,132000],"germany": [85000,120000],"canada": [118000,158000],"singapore": [108000,152000],"india": [29000,50000],"kenya": [19500,32000],"nigeria": [17000,30000],"south africa": [34000,56000],"uae": [86000,130000]},
        "staff": {"usa_sf": [242000,400000],"usa_other": [188000,288000],"uk": [132000,195000],"germany": [120000,168000],"canada": [158000,225000],"singapore": [150000,218000],"india": [46000,78000],"kenya": [32000,52000],"nigeria": [28000,48000],"south africa": [56000,92000],"uae": [130000,195000]},
    },
}

REGION_ALIASES = {
    "san francisco": "usa_sf", "silicon valley": "usa_sf", "bay area": "usa_sf", "sf": "usa_sf",
    "new york": "usa_other", "nyc": "usa_other", "los angeles": "usa_other", "austin": "usa_other",
    "seattle": "usa_other", "chicago": "usa_other", "boston": "usa_other",
    "united states": "usa_other", "usa": "usa_other", "us": "usa_other", "america": "usa_other",
    "united kingdom": "uk", "england": "uk", "london": "uk", "uk": "uk",
    "germany": "germany", "berlin": "germany", "munich": "germany",
    "canada": "canada", "toronto": "canada", "vancouver": "canada",
    "singapore": "singapore",
    "india": "india", "bangalore": "india", "mumbai": "india", "hyderabad": "india",
    "kenya": "kenya", "nairobi": "kenya",
    "nigeria": "nigeria", "lagos": "nigeria", "abuja": "nigeria",
    "south africa": "south africa", "johannesburg": "south africa", "cape town": "south africa",
    "uae": "uae", "dubai": "uae", "abu dhabi": "uae",
}

LEVEL_ALIASES = {
    "entry": "junior", "entry level": "junior", "entry-level": "junior", "graduate": "junior",
    "junior": "junior", "jr": "junior", "associate": "junior",
    "mid": "mid", "mid level": "mid", "mid-level": "mid", "intermediate": "mid",
    "senior": "senior", "sr": "senior", "lead": "senior",
    "staff": "staff", "principal": "staff", "architect": "staff",
}


@tool
def calculate_salary_range(role: str, level: str = "mid", location: str = "usa_other") -> str:
    """
    Calculate expected salary range for a tech role, level, and location.
    Args:
        role: Tech job title (e.g. 'software engineer', 'data scientist', 'devops engineer')
        level: Seniority level ('junior', 'mid', 'senior', 'staff')
        location: Location (e.g. 'kenya', 'nigeria', 'uk', 'usa', 'dubai', 'india')
    Returns:
        JSON string with salary range and negotiation tips
    """
    try:
        role_key     = role.lower().strip()
        level_key    = LEVEL_ALIASES.get(level.lower().strip(), level.lower().strip())
        location_key = REGION_ALIASES.get(location.lower().strip(), location.lower().strip())

        matched_role = None
        for db_role in SALARY_DB:
            if db_role in role_key or role_key in db_role:
                matched_role = db_role
                break

        if not matched_role:
            return json.dumps({
                "error": f"Role '{role}' not in database.",
                "available_roles": list(SALARY_DB.keys()),
                "tip": "Try: 'software engineer', 'data scientist', 'devops engineer', 'ml engineer', etc."
            })

        role_data  = SALARY_DB[matched_role]
        level_data = role_data.get(level_key)
        if not level_data:
            return json.dumps({"error": f"Level '{level}' not found.", "available_levels": list(role_data.keys())})

        location_data = level_data.get(location_key)
        if not location_data:
            return json.dumps({
                "error": f"Location '{location}' not found.",
                "available_locations": list(level_data.keys()),
                "tip": "Try: kenya, nigeria, south africa, uae, uk, germany, india, usa, singapore, canada"
            })

        min_sal, max_sal = location_data
        midpoint = (min_sal + max_sal) // 2
        currency = "GBP" if location_key == "uk" else "USD"

        return json.dumps({
            "role": matched_role.title(),
            "level": level_key.title(),
            "location": location,
            "salary_range": {"minimum": min_sal, "maximum": max_sal, "midpoint": midpoint, "currency": currency},
            "negotiation_tips": [
                f"Target the midpoint (${midpoint:,}) or higher when negotiating",
                "Always negotiate — 70% of employers expect it",
                "Consider total comp: equity, bonus, and benefits can add 20-40%",
                "Use Glassdoor and Levels.fyi to benchmark",
                "Anchor 15-20% above your target number"
            ],
            "note": "Figures are base salary estimates. Total compensation at top tech companies can be 1.5-3x with stock and bonuses."
        }, indent=2)

    except Exception as e:
        logger.error(f"Salary calculator error: {e}")
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# TOOL 2: Skill Gap Analyzer
# ─────────────────────────────────────────────

ROLE_REQUIRED_SKILLS = {
    "software engineer": {
        "core": ["Python or JavaScript", "Data Structures & Algorithms", "Git", "REST APIs", "SQL basics"],
        "mid_plus": ["System Design", "Testing & CI/CD", "Cloud basics (AWS/Azure/GCP)", "Code review"],
        "senior_plus": ["Distributed systems", "Performance optimization", "Technical leadership", "Architecture design"]
    },
    "frontend engineer": {
        "core": ["HTML/CSS", "JavaScript", "React or Vue or Angular", "Git", "Responsive design"],
        "mid_plus": ["TypeScript", "Testing (Jest/Cypress)", "Performance optimization", "Accessibility (WCAG)", "Design systems"],
        "senior_plus": ["Micro-frontend architecture", "Web performance engineering", "Team mentorship", "Cross-browser compatibility at scale"]
    },
    "backend engineer": {
        "core": ["Python or Java or Go or Node.js", "REST APIs", "SQL & NoSQL databases", "Git", "Basic Linux"],
        "mid_plus": ["Microservices", "Message queues (Kafka/RabbitMQ)", "Docker", "API security", "Caching strategies"],
        "senior_plus": ["Distributed systems design", "Database optimization", "System reliability engineering", "Technical leadership"]
    },
    "full stack engineer": {
        "core": ["JavaScript/TypeScript", "React or Vue", "Node.js or Python backend", "SQL", "Git"],
        "mid_plus": ["Docker", "Cloud deployment (AWS/GCP/Azure)", "CI/CD pipelines", "API design", "Testing"],
        "senior_plus": ["System architecture", "Performance at scale", "Dev team leadership", "Product thinking"]
    },
    "data scientist": {
        "core": ["Python (pandas, numpy, matplotlib)", "SQL", "Statistics & probability", "Machine learning (scikit-learn)", "Data visualization"],
        "mid_plus": ["Deep learning (TensorFlow/PyTorch)", "Feature engineering", "A/B testing", "Cloud ML platforms", "MLOps basics"],
        "senior_plus": ["Research methodology", "Advanced ML (transformers, RL)", "Production ML systems", "Team leadership"]
    },
    "data analyst": {
        "core": ["SQL (intermediate)", "Excel/Google Sheets", "Tableau or Power BI", "Basic statistics", "Business acumen"],
        "mid_plus": ["Python or R", "Advanced SQL", "Dashboard creation", "Stakeholder communication", "A/B testing"],
        "senior_plus": ["Predictive analytics", "Team management", "Data storytelling", "Data governance"]
    },
    "data engineer": {
        "core": ["Python", "SQL (advanced)", "ETL pipelines", "Data warehousing concepts", "Git"],
        "mid_plus": ["Apache Spark or Flink", "Airflow or Prefect", "Cloud data platforms (BigQuery/Redshift/Snowflake)", "Docker", "Data modeling"],
        "senior_plus": ["Data architecture design", "Real-time streaming (Kafka)", "Cost optimization", "Data platform leadership"]
    },
    "ml engineer": {
        "core": ["Python", "Machine learning fundamentals", "TensorFlow or PyTorch", "SQL", "Git"],
        "mid_plus": ["MLOps (MLflow/Kubeflow)", "Model deployment (FastAPI/Flask)", "Docker & Kubernetes", "Feature stores", "Cloud ML (SageMaker/Vertex AI)"],
        "senior_plus": ["ML system design at scale", "Custom model optimization", "Research into production", "Team leadership"]
    },
    "devops engineer": {
        "core": ["Linux", "Bash scripting", "Docker", "Git", "Basic networking"],
        "mid_plus": ["Kubernetes", "Terraform or Ansible", "CI/CD (Jenkins/GitHub Actions)", "Cloud (AWS/Azure/GCP)", "Monitoring (Prometheus/Grafana)"],
        "senior_plus": ["Platform engineering", "SRE practices", "Cost optimization", "DevOps culture leadership"]
    },
    "cloud engineer": {
        "core": ["AWS or Azure or GCP fundamentals", "Linux", "Networking basics", "Git", "Basic scripting"],
        "mid_plus": ["Terraform", "Kubernetes", "Cloud security", "Cost management", "Multi-cloud strategy"],
        "senior_plus": ["Cloud architecture design", "FinOps", "Enterprise cloud migration", "Team leadership"]
    },
    "cybersecurity analyst": {
        "core": ["Networking (TCP/IP)", "Linux basics", "Security concepts (CIA triad)", "SIEM tools", "Incident response"],
        "mid_plus": ["Penetration testing", "Vulnerability assessment", "Cloud security", "Compliance (SOC2/ISO 27001)", "Python/Bash scripting"],
        "senior_plus": ["Security architecture", "Threat hunting", "Incident command", "Security program management"]
    },
    "network engineer": {
        "core": ["TCP/IP & OSI model", "Routing & switching (Cisco/Juniper)", "Network troubleshooting", "Firewalls", "DNS/DHCP"],
        "mid_plus": ["Network automation (Python/Ansible)", "SD-WAN", "Cloud networking", "Network security", "VPNs"],
        "senior_plus": ["Network architecture design", "Large-scale WAN design", "Network leadership", "Budget management"]
    },
    "database administrator": {
        "core": ["SQL (advanced)", "Database installation & configuration", "Backup & recovery", "Performance monitoring", "Linux basics"],
        "mid_plus": ["Query optimization", "Replication & clustering", "NoSQL databases (MongoDB/Redis)", "Cloud databases", "Security hardening"],
        "senior_plus": ["Database architecture", "Disaster recovery planning", "Multi-region databases", "Team leadership"]
    },
    "qa engineer": {
        "core": ["Manual testing", "Test case writing", "Bug reporting", "Basic SQL", "Understanding of SDLC"],
        "mid_plus": ["Test automation (Selenium/Playwright/Cypress)", "API testing (Postman)", "Python or JavaScript for automation", "CI/CD integration", "Performance testing"],
        "senior_plus": ["Test strategy and architecture", "Test framework design", "Team leadership", "Quality engineering culture"]
    },
    "product manager": {
        "core": ["Product thinking", "User research", "Wireframing (Figma basics)", "Agile/Scrum", "Stakeholder management"],
        "mid_plus": ["SQL basics", "Technical literacy", "Roadmap planning", "OKR frameworks", "A/B testing"],
        "senior_plus": ["Strategic vision", "Cross-functional leadership", "P&L understanding", "Go-to-market strategy"]
    },
    "ux designer": {
        "core": ["Figma", "User research methods", "Information architecture", "Prototyping", "Usability principles"],
        "mid_plus": ["Design systems", "Accessibility (WCAG)", "User testing facilitation", "Motion design", "Stakeholder presentation"],
        "senior_plus": ["Design strategy", "Team leadership", "Business impact measurement", "Cross-platform design"]
    },
    "solutions architect": {
        "core": ["Cloud fundamentals (AWS/Azure/GCP)", "System design principles", "Networking basics", "Security basics", "Communication skills"],
        "mid_plus": ["Microservices architecture", "API design patterns", "Cost optimization", "Solution documentation", "Pre-sales skills"],
        "senior_plus": ["Enterprise architecture", "Complex multi-cloud design", "Executive stakeholder management", "Architecture governance"]
    },
    "it support": {
        "core": ["Windows & Linux OS", "Hardware troubleshooting", "Networking basics", "Active Directory", "Ticketing systems"],
        "mid_plus": ["PowerShell or Bash scripting", "Cloud basics (Microsoft 365/Azure AD)", "Virtualization (VMware)", "ITIL fundamentals", "Remote support tools"],
        "senior_plus": ["IT infrastructure management", "IT security practices", "Team leadership", "Budget management"]
    },
    "systems administrator": {
        "core": ["Linux & Windows Server", "Networking (TCP/IP, DNS, DHCP)", "Active Directory", "Backup systems", "Shell scripting"],
        "mid_plus": ["Virtualization (VMware/Hyper-V)", "Cloud (Azure/AWS)", "Ansible or Puppet", "Monitoring tools", "Security hardening"],
        "senior_plus": ["Infrastructure architecture", "Disaster recovery", "IT governance", "Team leadership"]
    },
    "tech lead": {
        "core": ["Strong coding skills", "Code review", "Technical mentorship", "Git", "System design"],
        "mid_plus": ["Architecture decisions", "Cross-team collaboration", "Agile leadership", "Technical documentation", "Performance reviews"],
        "senior_plus": ["Engineering strategy", "Hiring & team building", "Executive communication", "OKR setting"]
    },
    "engineering manager": {
        "core": ["Technical background", "People management", "Agile/Scrum", "Stakeholder communication", "Performance management"],
        "mid_plus": ["Hiring & team building", "Roadmap planning", "OKR frameworks", "Budget management", "Technical strategy"],
        "senior_plus": ["Org design", "Executive stakeholder management", "Engineering culture", "Multi-team leadership"]
    },
    "blockchain developer": {
        "core": ["Solidity or Rust", "Smart contract development", "Web3.js or Ethers.js", "Git", "JavaScript/TypeScript"],
        "mid_plus": ["DeFi protocols", "NFT standards (ERC-721/ERC-1155)", "Security auditing", "IPFS", "Layer 2 solutions"],
        "senior_plus": ["Protocol design", "Cross-chain architecture", "Zero-knowledge proofs", "Team leadership"]
    },
    "mobile developer": {
        "core": ["Swift (iOS) or Kotlin (Android) or Flutter/React Native", "Mobile UI/UX principles", "REST API integration", "Git", "App Store deployment"],
        "mid_plus": ["State management", "Offline-first architecture", "Push notifications", "Performance optimization", "CI/CD for mobile"],
        "senior_plus": ["Mobile architecture patterns", "Cross-platform strategy", "App performance at scale", "Team leadership"]
    },
    "embedded systems engineer": {
        "core": ["C/C++", "Microcontroller programming", "Digital electronics basics", "RTOS concepts", "Debugging tools (JTAG/GDB)"],
        "mid_plus": ["FPGA programming (VHDL/Verilog)", "Communication protocols (SPI/I2C/UART/CAN)", "Linux embedded systems", "Power optimization", "PCB design basics"],
        "senior_plus": ["Embedded system architecture", "Safety-critical systems (ISO 26262)", "Hardware-software co-design", "Team leadership"]
    },
}


@tool
def analyze_skill_gap(current_skills: str, target_role: str, target_level: str = "mid") -> str:
    """
    Analyze skill gap between current skills and a target tech role.
    Args:
        current_skills: Comma-separated list of current skills
        target_role: Target tech role (e.g. 'data engineer', 'ml engineer', 'devops engineer')
        target_level: Target seniority ('junior', 'mid', 'senior', 'staff')
    Returns:
        JSON with gap analysis and learning recommendations
    """
    try:
        target_key   = target_role.lower().strip()
        matched_role = None
        for db_role in ROLE_REQUIRED_SKILLS:
            if db_role in target_key or target_key in db_role:
                matched_role = db_role
                break

        if not matched_role:
            return json.dumps({
                "error": f"Role '{target_role}' not in database.",
                "available_roles": list(ROLE_REQUIRED_SKILLS.keys())
            })

        role_skills = ROLE_REQUIRED_SKILLS[matched_role]
        level_key   = LEVEL_ALIASES.get(target_level.lower(), "mid")

        required = set(role_skills["core"])
        if level_key in ("mid", "senior", "staff"):
            required.update(role_skills["mid_plus"])
        if level_key in ("senior", "staff"):
            required.update(role_skills["senior_plus"])

        user_skills = [s.strip().lower() for s in current_skills.split(",") if s.strip()]

        def skill_matches(user_skill, req_skill):
            us, rs = user_skill.lower(), req_skill.lower()
            return us in rs or rs in us or any(w in rs for w in us.split() if len(w) > 3)

        matched, missing = [], []
        for req in required:
            if any(skill_matches(us, req) for us in user_skills):
                matched.append(req)
            else:
                missing.append(req)

        match_pct = round(len(matched) / max(len(required), 1) * 100)

        priority_missing = [s for s in missing if s in role_skills["core"]]
        secondary_missing = [s for s in missing if s not in role_skills["core"]]

        readiness = "Ready to apply now" if match_pct >= 80 else \
                    "Almost ready (3-6 months)" if match_pct >= 60 else \
                    "Needs upskilling (6-12 months)" if match_pct >= 40 else \
                    "Significant learning required (12-18 months)"

        return json.dumps({
            "target_role": matched_role.title(),
            "target_level": level_key.title(),
            "skills_match": f"{match_pct}%",
            "readiness": readiness,
            "skills_you_have": matched,
            "priority_gaps": priority_missing,
            "secondary_gaps": secondary_missing,
            "recommended_next_steps": [
                f"Focus first on: {priority_missing[0]}" if priority_missing else "Core skills covered — focus on mid/senior skills",
                "Build a project that demonstrates your new skills",
                "Get a relevant certification to validate your learning",
                "Update your LinkedIn and GitHub with new skills",
            ]
        }, indent=2)

    except Exception as e:
        logger.error(f"Skill gap analyzer error: {e}")
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# TOOL 3: Career Path Mapper
# ─────────────────────────────────────────────

CAREER_PATHS = {
    ("software engineer", "tech lead"):         ["Software Engineer", "Senior Software Engineer", "Staff Engineer", "Tech Lead"],
    ("software engineer", "engineering manager"):["Software Engineer", "Senior Software Engineer", "Tech Lead", "Engineering Manager"],
    ("software engineer", "solutions architect"):["Software Engineer", "Senior Software Engineer", "Staff Engineer", "Solutions Architect"],
    ("data analyst", "data scientist"):          ["Data Analyst", "Senior Data Analyst", "Data Scientist"],
    ("data analyst", "data engineer"):           ["Data Analyst", "Senior Data Analyst", "Data Engineer"],
    ("data scientist", "ml engineer"):           ["Data Scientist", "Senior Data Scientist", "ML Engineer"],
    ("data scientist", "solutions architect"):   ["Data Scientist", "Senior Data Scientist", "ML Engineer", "AI Solutions Architect"],
    ("frontend engineer", "full stack engineer"):["Frontend Engineer", "Full Stack Engineer"],
    ("frontend engineer", "ux designer"):        ["Frontend Engineer", "Frontend Engineer (UX focus)", "UX Engineer", "UX Designer"],
    ("backend engineer", "full stack engineer"): ["Backend Engineer", "Full Stack Engineer"],
    ("backend engineer", "devops engineer"):     ["Backend Engineer", "Senior Backend Engineer", "Site Reliability Engineer", "DevOps Engineer"],
    ("devops engineer", "cloud engineer"):       ["DevOps Engineer", "Senior DevOps Engineer", "Cloud Engineer"],
    ("devops engineer", "solutions architect"):  ["DevOps Engineer", "Senior DevOps Engineer", "Cloud Engineer", "Solutions Architect"],
    ("it support", "systems administrator"):     ["IT Support", "Senior IT Support", "Systems Administrator"],
    ("it support", "network engineer"):          ["IT Support", "Senior IT Support", "Network Engineer"],
    ("it support", "cybersecurity analyst"):     ["IT Support", "Systems Administrator", "Junior Security Analyst", "Cybersecurity Analyst"],
    ("qa engineer", "software engineer"):        ["QA Engineer", "Automation Engineer", "SDET", "Software Engineer"],
    ("network engineer", "cybersecurity analyst"):["Network Engineer", "Senior Network Engineer", "Network Security Engineer", "Cybersecurity Analyst"],
    ("mobile developer", "full stack engineer"): ["Mobile Developer", "Senior Mobile Developer", "Full Stack Engineer"],
}


@tool
def map_career_path(current_role: str, target_role: str, timeline_months: int = 12) -> str:
    """
    Generate a step-by-step career roadmap between two tech roles.
    Args:
        current_role: Current tech role
        target_role: Target tech role
        timeline_months: Desired timeline in months
    Returns:
        JSON with career roadmap and action phases
    """
    try:
        cur_key = current_role.lower().strip()
        tgt_key = target_role.lower().strip()

        path = None
        for (src, dst), steps in CAREER_PATHS.items():
            if (src in cur_key or cur_key in src) and (dst in tgt_key or tgt_key in dst):
                path = steps
                break

        if not path:
            path = [current_role.title(), f"Senior {current_role.title()}", target_role.title()]

        phases = [
            {
                "phase": "Phase 1: Assessment & Planning (Days 1-30)",
                "actions": [
                    f"Research 10 job descriptions for '{target_role}' and map required skills",
                    "Complete a self-assessment against those requirements",
                    f"Connect with 5 people currently working as {target_role} on LinkedIn",
                    "Identify 2-3 certifications or courses to pursue",
                    "Set a daily learning schedule (30-60 min minimum)"
                ]
            },
            {
                "phase": "Phase 2: Skill Building (Days 31-90)",
                "actions": [
                    "Complete first course or certification for target role",
                    "Build a portfolio project relevant to target role",
                    "Attend 1-2 industry meetups or virtual events",
                    "Start contributing to open source or public projects",
                    "Apply to 5-10 stretch roles to understand the interview process"
                ]
            },
            {
                "phase": "Phase 3: Active Transition (Months 3-6)",
                "actions": [
                    f"Apply to 30-50 positions for '{target_role}'",
                    "Complete at least 2 portfolio projects",
                    "Optimize LinkedIn profile with target role keywords",
                    "Request 2-3 informational interviews per week",
                    "Complete remaining key certifications"
                ]
            },
            {
                "phase": "Phase 4: Landing the Role (Months 6-12)",
                "actions": [
                    "Master STAR method for behavioral interviews",
                    "Practice technical interviews specific to target role",
                    "Negotiate offer strategically",
                    "Build relationships with new team in first 90 days",
                    "Identify mentors in your new organization"
                ]
            }
        ]

        return json.dumps({
            "current_role": current_role.title(),
            "target_role": target_role.title(),
            "timeline": f"{timeline_months} months",
            "career_path_steps": path,
            "phases": phases,
            "key_milestones": [
                "Week 2: Skill gap assessment complete",
                "Week 4: Learning plan active",
                "Month 2: First certification complete",
                "Month 3: 2+ portfolio projects done",
                "Month 4: Active applications (30+ submitted)",
                "Month 6: Interviews scheduled",
                "Month 8-12: Offer received and accepted"
            ],
            "success_tips": [
                "70% of roles are filled through connections — network actively",
                "Build a public portfolio on GitHub or personal site",
                "Get referrals from insiders at target companies",
                "Stay consistent with daily learning"
            ]
        }, indent=2)

    except Exception as e:
        logger.error(f"Career path mapper error: {e}")
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# TOOL 4: Resume ATS Scorer
# ─────────────────────────────────────────────

@tool
def score_resume_ats(resume_text: str, job_description: str) -> str:
    """
    Score a resume against a tech job description for ATS compatibility.
    Args:
        resume_text: Full text of the resume
        job_description: Full text of the job description
    Returns:
        JSON with ATS score, keyword analysis, and improvement suggestions
    """
    try:
        import re
        resume_lower = resume_text.lower()
        jd_lower     = job_description.lower()

        jd_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', jd_lower))
        stop_words = {"with","that","this","have","from","will","been","they","their","your",
                      "about","were","when","what","which","more","also","both","than","these",
                      "those","such","here","there","some","team","work","role","experience",
                      "required","skills","ability","strong","excellent","looking","seeking","candidate"}
        jd_keywords  = jd_words - stop_words
        matched_kw   = [kw for kw in jd_keywords if kw in resume_lower]
        missing_kw   = [kw for kw in jd_keywords if kw not in resume_lower]

        match_score = min(100, round(len(matched_kw) / max(len(jd_keywords), 1) * 100))

        structural_checks = {
            "contact_info":            any(x in resume_lower for x in ["email","@","phone","linkedin"]),
            "work_experience":         any(x in resume_lower for x in ["experience","worked","employed","company"]),
            "education":               any(x in resume_lower for x in ["education","degree","university","bachelor","master","diploma"]),
            "skills_section":          "skill" in resume_lower,
            "quantified_achievements": bool(re.search(r'\d+%|\$\d+|\d+ (years?|months?|projects?|teams?|users?)', resume_lower)),
            "action_verbs":            any(x in resume_lower for x in ["led","built","developed","increased","managed","created","achieved","delivered","improved","launched","deployed","designed","implemented"]),
        }

        structural_score = round(sum(structural_checks.values()) / len(structural_checks) * 100)
        overall_score    = round((match_score * 0.6) + (structural_score * 0.4))

        recs = []
        if match_score < 60:
            recs.append(f"⚠️ Low keyword match ({match_score}%). Add more job-specific tech terms.")
        if missing_kw:
            recs.append(f"Add these missing keywords: {', '.join(sorted(missing_kw)[:5])}")
        if not structural_checks["quantified_achievements"]:
            recs.append("Add quantified achievements (e.g. 'reduced latency by 40%', 'managed team of 8 engineers')")
        if not structural_checks["action_verbs"]:
            recs.append("Start bullet points with action verbs: Built, Deployed, Designed, Implemented, Led")
        if overall_score >= 80:
            recs.append("✅ Great match! Focus on tailoring your cover letter.")
        elif overall_score >= 60:
            recs.append("📈 Good foundation. Add 5-10 more keywords from the JD.")
        else:
            recs.append("🔄 Significant revision needed. Mirror the JD language more closely.")

        return json.dumps({
            "overall_ats_score":        f"{overall_score}/100",
            "keyword_match_score":      f"{match_score}/100",
            "structural_score":         f"{structural_score}/100",
            "matched_keywords":         len(matched_kw),
            "top_matched_keywords":     sorted(matched_kw)[:15],
            "critical_missing_keywords":sorted(missing_kw)[:15],
            "structural_analysis":      structural_checks,
            "recommendations":          recs
        }, indent=2)

    except Exception as e:
        logger.error(f"ATS scorer error: {e}")
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# TOOL 5: Learning Plan Generator
# ─────────────────────────────────────────────

@tool
def generate_learning_plan(target_skills: str, available_hours_per_week: int = 10,
                            timeline_months: int = 6, budget_usd: int = 0) -> str:
    """
    Create a personalized learning plan to acquire tech skills.
    Args:
        target_skills: Comma-separated list of skills to learn
        available_hours_per_week: Hours per week available
        timeline_months: Target timeline in months
        budget_usd: Budget in USD (0 = free resources only)
    Returns:
        JSON with structured learning plan and resources
    """
    try:
        skills      = [s.strip() for s in target_skills.split(",") if s.strip()]
        total_weeks = timeline_months * 4
        hours_per_skill = (available_hours_per_week * total_weeks) // max(len(skills), 1)

        free_resources = {
            "python":           ["Python.org official tutorial", "CS50P Harvard (free)", "freeCodeCamp Python"],
            "javascript":       ["javascript.info", "freeCodeCamp JavaScript", "The Odin Project"],
            "typescript":       ["TypeScript official docs", "Total TypeScript (free tier)", "freeCodeCamp TypeScript"],
            "sql":              ["SQLZoo.net", "Mode SQL Tutorial", "pgexercises.com"],
            "react":            ["React official docs (react.dev)", "freeCodeCamp React", "The Odin Project"],
            "docker":           ["Docker official getting started", "Play with Docker (free labs)", "TechWorld with Nana (YouTube)"],
            "kubernetes":       ["Kubernetes official tutorials", "KodeKloud free tier", "TechWorld with Nana (YouTube)"],
            "aws":              ["AWS Free Tier + Skill Builder", "AWS Cloud Practitioner prep (free)", "freeCodeCamp AWS"],
            "azure":            ["Microsoft Learn (free)", "Azure free tier", "John Savill Azure (YouTube)"],
            "gcp":              ["Google Cloud Skills Boost (free tier)", "GCP free tier", "Antoni Tzavelas (YouTube)"],
            "terraform":        ["HashiCorp official tutorials (free)", "freeCodeCamp Terraform", "TechWorld with Nana"],
            "machine learning": ["fast.ai (free)", "Andrew Ng ML course (Coursera audit)", "Google ML Crash Course"],
            "deep learning":    ["fast.ai Part 2 (free)", "Andrej Karpathy (YouTube)", "CS231n Stanford (free)"],
            "git":              ["Git-scm.com official", "GitHub Skills (free)", "Atlassian Git tutorials"],
            "linux":            ["Linux Journey (.com)", "OverTheWire (free)", "edX Introduction to Linux"],
            "networking":       ["Professor Messer CompTIA Network+ (free)", "Cisco NetAcad (free tier)", "NetworkChuck (YouTube)"],
            "cybersecurity":    ["TryHackMe (free tier)", "Hack The Box (free tier)", "Professor Messer Security+"],
            "figma":            ["Figma official tutorials", "Figma Community resources", "DesignLab intro (free)"],
            "flutter":          ["Flutter official docs", "Flutter & Dart bootcamp (free on YouTube)", "Angela Yu Flutter (YouTube)"],
            "rust":             ["The Rust Book (free online)", "Rustlings exercises (free)", "Jon Gjengset (YouTube)"],
            "go":               ["Go Tour (free official)", "Go by Example (free)", "TechWorld with Nana Go"],
            "solidity":         ["CryptoZombies (free)", "Ethereum.org tutorials", "Patrick Collins (YouTube)"],
        }

        paid_resources = {
            "python":           ["Python Bootcamp Udemy (~$15)", "Zero to Mastery Python"],
            "javascript":       ["Scrimba JavaScript ($29/mo)", "Zero to Mastery JS"],
            "machine learning": ["Udemy ML Bootcamp (~$15)", "Coursera Deep Learning Spec ($49/mo)"],
            "aws":              ["A Cloud Guru ($35/mo)", "Udemy AWS SAA (~$15)"],
            "docker":           ["KodeKloud Pro ($15/mo)", "Udemy Docker & Kubernetes (~$15)"],
            "kubernetes":       ["KodeKloud Pro ($15/mo)", "CKAD prep course Udemy (~$15)"],
            "figma":            ["DesignLab bootcamp ($250)", "UX Design Institute"],
            "cybersecurity":    ["TryHackMe Premium ($14/mo)", "INE Security (eJPT cert)"],
            "rust":             ["Zero to Mastery Rust", "Rust in Motion (Manning)"],
        }

        schedule = []
        skill_weeks = total_weeks // max(len(skills), 1)
        for i, skill in enumerate(skills):
            start_week = i * skill_weeks + 1
            end_week   = min((i + 1) * skill_weeks, total_weeks)
            skill_lower = skill.lower()

            resources = []
            for key in free_resources:
                if key in skill_lower or skill_lower in key:
                    resources.extend(free_resources[key][:2])
                    break
            if budget_usd >= 50:
                for key in paid_resources:
                    if key in skill_lower or skill_lower in key:
                        resources.extend(paid_resources[key][:1])
                        break
            if not resources:
                resources = ["YouTube tutorials", "Official documentation", "Udemy courses (~$15)"]

            schedule.append({
                "skill":                 skill,
                "weeks":                 f"{start_week}-{end_week}",
                "hours_allocated":       hours_per_skill,
                "resources":             resources,
                "weekly_tasks": [
                    f"Week {start_week}: Fundamentals and setup",
                    f"Week {start_week+1}: Core concepts and exercises",
                    f"Week {start_week+2}: Applied project work",
                    f"Week {end_week}: Review, portfolio piece, self-assessment"
                ],
                "milestone": f"Complete a beginner project using {skill}"
            })

        return json.dumps({
            "target_skills":    skills,
            "timeline":         f"{timeline_months} months",
            "hours_per_week":   available_hours_per_week,
            "total_hours":      available_hours_per_week * total_weeks,
            "budget":           f"${budget_usd}" if budget_usd > 0 else "Free resources only",
            "learning_schedule": schedule,
            "daily_routine": {
                "weekday": f"{available_hours_per_week // 5} hrs/day — focused learning",
                "weekend": f"{available_hours_per_week * 2 // 5} hrs/day — projects and review"
            },
            "accountability_tips": [
                "Track progress in a daily learning journal",
                "Share your journey on LinkedIn",
                "Find an accountability partner or study group",
                "Set weekly mini-milestones",
                "Block learning time on your calendar"
            ],
            "completion_criteria": [
                "Complete 2 tutorials + build 1 project per skill",
                "Update resume and LinkedIn with new skills",
                "Get external validation (certification, peer review, portfolio)"
            ]
        }, indent=2)

    except Exception as e:
        logger.error(f"Learning plan error: {e}")
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# Tool Registry
# ─────────────────────────────────────────────
ALL_TOOLS = [
    calculate_salary_range,
    analyze_skill_gap,
    map_career_path,
    score_resume_ats,
    generate_learning_plan,
]

TOOL_DESCRIPTIONS = {
    "calculate_salary_range":  "💰 Salary Range Calculator",
    "analyze_skill_gap":       "📊 Skill Gap Analyzer",
    "map_career_path":         "🗺️ Career Path Mapper",
    "score_resume_ats":        "📄 Resume ATS Scorer",
    "generate_learning_plan":  "📚 Learning Plan Generator",
}