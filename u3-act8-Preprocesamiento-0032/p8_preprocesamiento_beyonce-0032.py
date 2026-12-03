import cv2
import numpy as np
import math
import os

print("Iris Chavez NC 0032")
# Crear carpeta para guardar las evidencias para el README
os.makedirs("resultados", exist_ok=True)

ruta_imagen = "beyonce.jpg"
print("Iris Chavez NC 0032")

contador_ventanas = 0

def mostrar_con_etiqueta(imagen, nombre_foto, ancho_ventana=380, alto_ventana=220):
    global contador_ventanas
    titulo_ventana = f"{nombre_foto} - Iris Chavez NC 0032"
    
    # Copia limpia en BGR para que Windows siempre dibuje la ventana sin fallar
    vista = imagen.copy()
    if len(vista.shape) == 2:
        vista = cv2.cvtColor(vista, cv2.COLOR_GRAY2BGR)
        
    cv2.namedWindow(titulo_ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo_ventana, ancho_ventana, alto_ventana)
    
    # Acomodar cada ventana en cuadrícula para que no se encimen
    col = contador_ventanas % 3
    fila = contador_ventanas // 3
    cv2.moveWindow(titulo_ventana, 40 + col * 400, 30 + fila * 250)
    contador_ventanas += 1
    
    cv2.setWindowProperty(titulo_ventana, cv2.WND_PROP_TOPMOST, 1)
    cv2.imshow(titulo_ventana, vista)
    cv2.waitKey(100)  # Da tiempo a Windows para dibujar cada ventana

# Función auxiliar para armar composiciones (como las de matplotlib del ejemplo)
def crear_panel(imagenes, titulos, filas, cols, tamano_celda=(320, 220)):
    celdas = []
    for img, tit in zip(imagenes, titulos):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        redim = cv2.resize(img, tamano_celda, interpolation=cv2.INTER_AREA)
        # Franja superior oscura con el título centrado (como blue channel, green channel, etc.)
        lienzo = np.full((tamano_celda[1] + 45, tamano_celda[0] + 30, 3), 25, dtype=np.uint8)
        lienzo[35:35 + tamano_celda[1], 15:15 + tamano_celda[0]] = redim
        (tw, _), _ = cv2.getTextSize(tit, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        pos_x = max(10, (lienzo.shape[1] - tw) // 2)
        cv2.putText(lienzo, tit, (pos_x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        celdas.append(lienzo)
    
    filas_img = []
    for r in range(filas):
        fila = np.hstack(celdas[r * cols:(r + 1) * cols])
        filas_img.append(fila)
    return np.vstack(filas_img)

# ==========================================
# 1. CARGA DE IMÁGENES Y LOS 3 CANALES JUNTOS (BGR)
# ==========================================
img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)
if img_color is None:
    raise FileNotFoundError(f"No se encontró '{ruta_imagen}'. Asegúrate de guardarla en esta carpeta.")

print("Dimensiones (alto, ancho, canales):", img_color.shape)

# Canal Azul (blue channel)
canal_azul = img_color.copy()
canal_azul[:, :, 1] = 0
canal_azul[:, :, 2] = 0

# Canal Verde (green channel)
canal_verde = img_color.copy()
canal_verde[:, :, 0] = 0
canal_verde[:, :, 2] = 0

# Canal Rojo (red channel)
canal_rojo = img_color.copy()
canal_rojo[:, :, 0] = 0
canal_rojo[:, :, 1] = 0

# Las 3 imágenes juntas en una sola fila (blue, green, red channel)
panel_canales = crear_panel(
    [canal_azul, canal_verde, canal_rojo],
    ["blue channel", "green channel", "red channel"],
    filas=1, cols=3, tamano_celda=(320, 200)
)
cv2.imwrite("resultados/1_tres_canales_bgr.jpg", panel_canales)
print("Iris Chavez NC 0032")

# ==========================================
# 2. VERSIÓN EN ESCALA DE GRISES
# ==========================================
img_gray = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
print("Dimensiones en escala de grises:", img_gray.shape)
cv2.imwrite("resultados/2_escala_grises.jpg", img_gray)
print("Iris Chavez NC 0032")

# ==========================================
# 3. DETECCIÓN DE ROSTRO Y OJOS (HAAR CASCADES)
# ==========================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

if len(faces_detected) == 0:
    raise ValueError("No se detectó ningún rostro. Intenta con otra foto más frontal de Beyoncé.")

# 3A. Imagen a COLOR solo con 1 cuadro verde del rostro
img_solo_rostro = img_color.copy()
(x, y, w, h) = faces_detected[0]
cv2.rectangle(img_solo_rostro, (x, y), (x + w, y + h), (0, 255, 0), 3)
cv2.imwrite("resultados/3a_deteccion_rostro.jpg", img_solo_rostro)

# 3B. Imagen a COLOR con cuadro verde del rostro + cuadros blancos de ojos
img_rostro_ojos = img_solo_rostro.copy()
roi_gray = img_gray[y:y+h, x:x+w]
eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(img_rostro_ojos, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

cv2.imwrite("resultados/3b_deteccion_rostro_ojos.jpg", img_rostro_ojos)
print("Iris Chavez NC 0032")

# ==========================================
# 4. ENDEREZAR LA IMAGEN (ORIGINAL VS ROTATED JUNTAS)
# ==========================================
img_rotated = img_color.copy()

if len(eyes) >= 2:
    dos_ojos = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    eyes_sorted = sorted(dos_ojos, key=lambda e: e[0])
    (ex1, ey1, ew1, eh1) = eyes_sorted[0]
    (ex2, ey2, ew2, eh2) = eyes_sorted[1]

    ojo_izq = (x + ex1 + ew1 // 2, y + ey1 + eh1 // 2)
    ojo_der = (x + ex2 + ew2 // 2, y + ey2 + eh2 // 2)

    dy = ojo_der[1] - ojo_izq[1]
    dx = ojo_der[0] - ojo_izq[0]
    angulo = math.degrees(math.atan2(dy, dx))
    print(f"Ángulo de inclinación detectado: {angulo:.2f}°")

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
else:
    print("Se detectaron menos de 2 ojos; se omite la rotación.")

# Las 2 juntas lado a lado: original y rotated
panel_rotacion = crear_panel(
    [img_color, img_rotated],
    ["original", "rotated"],
    filas=1, cols=2, tamano_celda=(360, 220)
)
cv2.imwrite("resultados/4_original_vs_rotated.jpg", panel_rotacion)
print("Iris Chavez NC 0032")

# ==========================================
# 5. RECORTE DE LA CARA (DOBLE CUADRO VERDE Y RECORTE A COLOR)
# ==========================================
gray_rotated = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
faces_rot = face_cascade.detectMultiScale(gray_rotated, scaleFactor=1.1, minNeighbors=5)

if len(faces_rot) > 0:
    (x, y, w, h) = faces_rot[0]

p = 25  # Relleno (padding) en píxeles
y1 = max(0, y - p + 1)
y2 = min(img_rotated.shape[0], y + h + p)
x1 = max(0, x - p + 1)
x2 = min(img_rotated.shape[1], x + w + p)

# 5A. Imagen rotada con los DOS cuadros verdes (cara + padding)
img_doble_cuadro = img_rotated.copy()
cv2.rectangle(img_doble_cuadro, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.rectangle(img_doble_cuadro, (x1, y1), (x2, y2), (0, 255, 0), 2)
cv2.imwrite("resultados/5a_doble_cuadro_padding.jpg", img_doble_cuadro)

# 5B. Recorte limpio a COLOR
crop = img_rotated[y1:y2, x1:x2]
cv2.imwrite("resultados/5b_recorte_cara.jpg", crop)
print("Iris Chavez NC 0032")

# ==========================================
# 6. REDIMENSIONAMIENTO DE IMÁGENES (CUADRÍCULA 2x2)
# ==========================================
tamano_objetivo = (224, 224)

img_cubic = cv2.resize(crop, tamano_objetivo, interpolation=cv2.INTER_CUBIC)
img_nearest = cv2.resize(crop, tamano_objetivo, interpolation=cv2.INTER_NEAREST)
img_linear = cv2.resize(crop, tamano_objetivo, interpolation=cv2.INTER_LINEAR)
img_area = cv2.resize(crop, tamano_objetivo, interpolation=cv2.INTER_AREA)

# Las 4 juntas en cuadrícula 2x2 (cubic, nearest, linear, area)
panel_resize = crear_panel(
    [img_cubic, img_nearest, img_linear, img_area],
    ["cubic", "nearest", "linear", "area"],
    filas=2, cols=2, tamano_celda=(224, 224)
)
cv2.imwrite("resultados/6_comparacion_redimensionamiento.jpg", panel_resize)
print("Iris Chavez NC 0032")

# ==========================================
# 7. NORMALIZACIÓN (A COLOR)
# ==========================================
norm_img = cv2.normalize(img_area, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
cv2.imwrite("resultados/7_normalizada.jpg", norm_img)
print("Normalización lista. Min/Max:", norm_img.min(), norm_img.max())
# ==========================================
# MOSTRAR TODAS LAS ETAPAS EN VENTANAS CHICAS
# ==========================================
mostrar_con_etiqueta(img_color, "0. Original (beyonce.jpg)", 340, 200)
mostrar_con_etiqueta(panel_canales, "1. Tres Canales (BGR)", 480, 160)
mostrar_con_etiqueta(img_gray, "2. Escala de Grises", 340, 200)
mostrar_con_etiqueta(img_solo_rostro, "3a. Deteccion Solo Rostro", 340, 200)
mostrar_con_etiqueta(img_rostro_ojos, "3b. Deteccion Rostro y Ojos", 340, 200)
mostrar_con_etiqueta(panel_rotacion, "4. Original vs Rotated", 440, 180)
mostrar_con_etiqueta(img_doble_cuadro, "5a. Doble Cuadro Padding", 340, 200)
mostrar_con_etiqueta(crop, "5b. Recorte Cara", 220, 220)
mostrar_con_etiqueta(panel_resize, "6. Redimensionamiento (4 metodos)", 280, 300)
mostrar_con_etiqueta(norm_img, "7. Normalizada", 240, 240)
cv2.moveWindow("7. Normalizada - Iris Chavez NC 0032", 950, 420)
print("Presiona cualquier tecla sobre una de las ventanas de imagen para cerrar...")
cv2.waitKey(0)
cv2.destroyAllWindows()
print("¡Listo! Todas las imágenes se guardaron en la carpeta 'resultados/'.")
print("Iris Chavez NC 0032")