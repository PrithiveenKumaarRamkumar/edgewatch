Throughput rows (as fast as each pipeline can go):
| Config | Clip | Side | Person | IRO fps | Laptop fps | IRO det p50 | IRO emo p50 | IRO CPU % | ARM MHz | °C | Flags |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion.yaml | faces_640 | 320 | – | 53.7 | 46.3 | 11.0 | 6.4 | 172 | 1500→1500 | 85.3 | 0006 |
| emotion.yaml | faces_640 | 640 | – | 21.7 | 19.8 | 39.3 | 6.4 | 186 | 2146→1500 | 84.8 | 0006 |
| emotion_fer.yaml | faces_640 | 320 | – | 74.0 | 72.5 | 5.5 | 4.7 | 126 | 2146→2256 | 84.2 | 0008 |
| emotion_fer.yaml | faces_640 | 640 | – | 72.9 | 83.6 | 5.8 | 4.8 | 126 | 2201→1500 | 82.6 | 0008 |
| yunet07_ferplus.yaml | faces_640 | 320 | – | 55.3 | – | 10.9 | 6.3 | 170 | 2256→1500 | 84.2 | 0008 |
| yunet07_ferplus.yaml | faces_640 | 640 | – | 22.0 | – | 38.7 | 6.3 | 184 | 2146→1500 | 84.8 | 0006 |
| retinaface07_ferplus.yaml | faces_640 | 320 | – | 32.1 | – | 23.2 | 6.2 | 153 | 1500→1500 | 84.2 | 0008 |
| retinaface07_ferplus.yaml | faces_640 | 640 | – | 10.6 | – | 87.9 | 6.2 | 156 | 1500→2201 | 83.7 | 0008 |
| yunet_mobilefacenet.yaml | faces_640 | 320 | – | 28.3 | 24.9 | 8.5 | 34.1 | 131 | 2146→2146 | 84.2 | 0008 |
| yunet_mobilefacenet.yaml | faces_640 | 640 | – | 15.6 | 14.4 | 39.1 | 41.1 | 156 | 2146→1500 | 84.8 | 0006 |
| ultraface_mini_xception.yaml | faces_640 | native | – | 55.1 | 38.8 | 14.9 | 2.9 | 160 | 1500→1500 | 84.2 | 0006 |
| retinaface_efficientnet_lite0.yaml | faces_640 | 320 | – | 21.8 | 27.6 | 19.4 | 25.0 | 135 | 2146→2146 | 83.7 | 0008 |
| retinaface_efficientnet_lite0.yaml | faces_640 | 640 | – | 9.2 | 12.2 | 82.8 | 28.6 | 148 | 2311→1500 | 85.3 | 0006 |
| retinaface_hsemotion.yaml | faces_640 | 320 | – | 9.8 | 17.4 | 19.5 | 94.9 | 115 | 1500→2146 | 83.7 | 0008 |
| retinaface_hsemotion.yaml | faces_640 | 640 | – | 6.0 | 9.4 | 79.3 | 97.7 | 130 | 1500→1500 | 84.2 | 0008 |
| yoloface_mobilenetv3_small.yaml | faces_640 | native | – | 3.4 | 5.1 | 279.3 | 9.0 | 185 | 2201→2146 | 83.7 | 0008 |
| emotion.yaml | faces_640 | 320 | yolov8n_320 | 37.7 | 34.5 | 10.1 | 6.4 | 176 | 2146→1500 | 85.3 | 0006 |
| emotion.yaml | faces_640 | 640 | yolov8n_320 | 18.1 | 17.7 | 39.0 | 6.4 | 185 | 2146→2146 | 83.7 | 0008 |
| emotion_fer.yaml | faces_640 | 320 | yolov8n_320 | 42.9 | 52.4 | 6.6 | 6.2 | 144 | 2201→2311 | 83.2 | 0008 |
| emotion_fer.yaml | faces_640 | 640 | yolov8n_320 | 44.2 | 49.9 | 6.9 | 6.2 | 148 | 2256→2201 | 83.2 | 0008 |
| emotion.yaml | eldercare | 320 | – | 90.5 | 65.0 | 10.8 | nan | 200 | 2256→2146 | 83.7 | 0008 |
| emotion.yaml | eldercare | 640 | – | 25.9 | 23.3 | 39.1 | nan | 195 | 1500→1500 | 85.3 | 0006 |
| emotion_fer.yaml | eldercare | 320 | – | 132.8 | 144.4 | 5.3 | nan | 128 | 2146→2256 | 84.2 | 0008 |
| emotion_fer.yaml | eldercare | 640 | – | 134.3 | 162.1 | 5.4 | 6.4 | 129 | 2256→2256 | 83.2 | 0008 |
| yunet07_ferplus.yaml | eldercare | 320 | – | 86.8 | – | 10.8 | nan | 200 | 2201→1500 | 84.2 | 0008 |
| yunet07_ferplus.yaml | eldercare | 640 | – | 25.7 | – | 39.1 | nan | 195 | 1500→1500 | 84.8 | 0006 |
| retinaface07_ferplus.yaml | eldercare | 320 | – | 40.4 | – | 24.0 | nan | 160 | 1500→2256 | 84.2 | 0008 |
| retinaface07_ferplus.yaml | eldercare | 640 | – | 11.4 | – | 84.9 | nan | 158 | 1500→2201 | 84.2 | 0008 |
| yunet_mobilefacenet.yaml | eldercare | 320 | – | 86.2 | 65.1 | 10.8 | nan | 200 | 1500→1500 | 84.8 | 0006 |
| yunet_mobilefacenet.yaml | eldercare | 640 | – | 25.6 | 23.3 | 39.3 | nan | 195 | 1500→1500 | 85.9 | 0006 |
| ultraface_mini_xception.yaml | eldercare | native | – | 65.6 | 42.8 | 15.1 | nan | 171 | 2146→2146 | 84.2 | 0008 |
| retinaface_efficientnet_lite0.yaml | eldercare | 320 | – | 40.6 | 43.5 | 20.2 | nan | 160 | 2201→1500 | 84.8 | 0006 |
| retinaface_efficientnet_lite0.yaml | eldercare | 640 | – | 11.4 | 14.0 | 84.7 | nan | 158 | 1500→2146 | 84.8 | 0008 |
| retinaface_hsemotion.yaml | eldercare | 320 | – | 40.3 | 40.5 | 24.2 | nan | 160 | 2201→1500 | 83.7 | 0008 |
| retinaface_hsemotion.yaml | eldercare | 640 | – | 11.4 | 14.2 | 84.7 | nan | 158 | 1500→1500 | 84.8 | 0006 |
| yoloface_mobilenetv3_small.yaml | eldercare | native | – | 3.5 | 5.2 | 279.7 | nan | 188 | 2201→1500 | 85.3 | 0006 |
| emotion.yaml | eldercare | 320 | yolov8n_320 | 59.5 | 52.7 | 10.8 | nan | 196 | 1500→1500 | 84.8 | 0006 |
| emotion.yaml | eldercare | 640 | yolov8n_320 | 22.6 | 21.6 | 39.1 | nan | 195 | 2146→1500 | 83.7 | 0008 |
| emotion_fer.yaml | eldercare | 320 | yolov8n_320 | 78.7 | 93.3 | 7.2 | nan | 147 | 2146→2201 | 83.2 | 0008 |
| emotion_fer.yaml | eldercare | 640 | yolov8n_320 | 78.7 | 95.5 | 7.3 | 6.4 | 148 | 2201→2146 | 82.6 | 0008 |

Real-time rows (each clip at 30 fps; frames the pipeline is late for are skipped):
| Config | Clip | OpenCV thr | Person check | IRO CPU % | Laptop CPU % | IRO skipped | Laptop skipped | IRO det p50 | IRO person p50 | person calls | ARM MHz | °C | Flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yunet07_ferplus.yaml | faces_640 | 1 | – | 57 | 70 | 0/435 | 0/435 | 13.4 | – | 0 | 2256→2256 | 83.2 | 0008 |
| yunet07_ferplus.yaml | faces_640 | 2 | – | 72 | – | 0/435 | – | 9.0 | – | 0 | 2256→2201 | 82.6 | 0008 |
| retinaface07_ferplus.yaml | faces_640 | 1 | – | 102 | 90 | 24/411 | 1/434 | 28.6 | – | 0 | 2311→1500 | 83.7 | 0008 |
| retinaface07_ferplus.yaml | faces_640 | 2 | – | 122 | – | 0/435 | – | 19.6 | – | 0 | 2256→2146 | 84.2 | 0008 |
| emotion_fer.yaml | faces_640 | 1 | – | 36 | – | 0/435 | – | 6.7 | – | 0 | 2146→1500 | 77.1 | 0000 |
| emotion_fer.yaml | faces_640 | 2 | – | 38 | – | 0/435 | – | 6.7 | – | 0 | 2400→1500 | 75.5 | 0000 |
| yunet07_ferplus.yaml | faces_640 | 1 | yolov8n_320 (1t) | 70 | 80 | 43/392 | 15/420 | 12.8 | 97.2 | 29 | 2400→2400 | 80.4 | 0000 |
| retinaface07_ferplus.yaml | faces_640 | 1 | yolov8n_320 (1t) | 102 | 95 | 94/341 | 26/409 | 28.2 | 104.8 | 29 | 2400→2201 | 84.2 | 0008 |
| yunet07_ferplus.yaml | eldercare | 1 | – | 47 | 54 | 0/1982 | 0/1982 | 12.5 | – | 0 | 1500→2400 | 80.4 | 0000 |
| yunet07_ferplus.yaml | eldercare | 2 | – | 65 | – | 0/1982 | – | 9.3 | – | 0 | 2400→1800 | 75.5 | 0000 |
| retinaface07_ferplus.yaml | eldercare | 1 | – | 92 | 81 | 0/1982 | 0/1982 | 28.4 | – | 0 | 2400→2201 | 83.2 | 0008 |
| retinaface07_ferplus.yaml | eldercare | 2 | – | 101 | – | 0/1982 | – | 19.3 | – | 0 | 2201→2146 | 83.2 | 0008 |
| emotion_fer.yaml | eldercare | 1 | – | 29 | – | 0/1982 | – | 6.8 | – | 0 | 2146→1500 | 71.0 | 0000 |
| emotion_fer.yaml | eldercare | 2 | – | 30 | – | 0/1982 | – | 6.7 | – | 0 | 2400→1600 | 68.3 | 0000 |
| yunet07_ferplus.yaml | eldercare | 1 | yolov8n_320 (1t) | 62 | 70 | 137/1845 | 67/1915 | 12.7 | 97.1 | 133 | 2400→2400 | 77.7 | 0000 |
| retinaface07_ferplus.yaml | eldercare | 1 | yolov8n_320 (1t) | 98 | 87 | 288/1694 | 89/1893 | 27.5 | 98.5 | 133 | 2400→2311 | 82.6 | 0008 |
