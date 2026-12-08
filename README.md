\# Analítica de Visión por Computadora con IA



Sistema local de analítica de video en tiempo real para detección de objetos y personas mediante \*\*OpenCV\*\* y \*\*YOLOv8\*\*, con monitoreo de aforo en escena y registro automatizado de alertas en \*\*SQLite\*\*.



!\[Demo Capture](assets/demo\_capture.png)



\## Características Principales

\- \*\*Inferencia eficiente en CPU:\*\* Utiliza `YOLOv8-nano` optimizado para ejecutarse fluido en computadores portátiles sin GPU dedicada.

\- \*\*Trazabilidad de eventos:\*\* Persistencia automática en base de datos local `SQLite` con control de \*cooldown\* para evitar duplicidad de alertas.

\- \*\*HUD operativo en vivo:\*\* Visualización de métricas de FPS, conteo instantáneo y estado de umbral.



\## Instalación y Ejecución

`pip install -r requirements.txt`  

`python src/detector.py`



> Presiona la tecla \*\*`s`\*\* durante la ejecución para guardar una captura en `assets/demo\_capture.png` y \*\*`q`\*\* para finalizar.



