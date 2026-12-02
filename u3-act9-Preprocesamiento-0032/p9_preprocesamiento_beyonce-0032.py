import cv2
import numpy as np
import math
import os

print("Iris Chavez NC 0032")
# Crear carpeta para guardar las evidencias para el README
os.makedirs("resultados", exist_ok=True)

ruta_imagen = "beyonce.jpg"
print("Iris Chavez NC 0032")

# Función para mostrar ventanas más chicas y con título/etiqueta NC 0032
def mostrar_con_etiqueta(imagen, nombre_foto, ancho_ventana=640, alto_ventana=360):
    titulo_ventana = f"{nombre_foto} - Iris Chavez NC 0032"
    vista = imagen.copy()
    
    # Si está en escala de grises (2 dimensiones), pasar a BGR para poner texto de color
    if len(vista.shape) == 2:
        vista = cv2.cvtColor(vista, cv2.COLOR_GRAY2BGR)
        
    # Ajustar tamaño del texto según el ancho real de la imagen
    escala = max(0.45, vista.shape[1] / 1100.0)
    grosor = max(1, int(escala * 2))
    texto = f"{nombre_foto} | NC 0032"
    
    # Recuadro negro de fondo para que el texto sea legible
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    cv2.rectangle(vista, (5, 5), (15 + tw, 15 + th), (0, 0, 0), -1)
    cv2.putText(vista, texto, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 255, 255), grosor)
    
    # Crear ventana redimensionable y ajustarla para que quepa en pantalla
    cv2.namedWindow(titulo_ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(titulo_ventana, ancho_ventana, alto_ventana)
    cv2.imshow(titulo_ventana, vista)

# ==========================================
# 1. CARGA DE IMÁGENES Y CANALES (BGR)
# ==========================================
img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)
if img_color is None:
    raise FileNotFoundError(f"No se encontró '{ruta_imagen}'. Asegúrate de guardarla en esta carpeta.")

print("Dimensiones (alto, ancho, canales):", img_color.shape)

# Aislar canal verde (en OpenCV el orden es B=0, G=1, R=2)
canal_verde = img_color.copy()
canal_verde[:, :, 0] = 0  # Eliminar Azul
canal_verde[:, :, 2] = 0  # Eliminar Rojo
cv2.imwrite("resultados/1_canal_verde.jpg", canal_verde)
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

img_deteccion = img_color.copy()
faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

if len(faces_detected) == 0:
    raise ValueError("No se detectó ningún rostro. Intenta con otra foto más frontal de Beyoncé.")

# Tomamos el primer rostro detectado
(x, y, w, h) = faces_detected[0]
cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Detección de ojos dentro del rectángulo del rostro
roi_gray = img_gray[y:y+h, x:x+w]
eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

cv2.imwrite("resultados/3_deteccion_rostro_ojos.jpg", img_deteccion)
print("Iris Chavez NC 0032")

# ==========================================
# 4. ENDEREZAR LA IMAGEN (ALINEACIÓN POR OJOS)
# ==========================================
img_rotated = img_color.copy()

if len(eyes) >= 2:
    # Ordenar los dos ojos principales de izquierda a derecha
    eyes_sorted = sorted(eyes[:2], key=lambda e: e[0])
    (ex1, ey1, ew1, eh1) = eyes_sorted[0]
    (ex2, ey2, ew2, eh2) = eyes_sorted[1]

    # Centros de cada ojo
    ojo_izq = (x + ex1 + ew1 // 2, y + ey1 + eh1 // 2)
    ojo_der = (x + ex2 + ew2 // 2, y + ey2 + eh2 // 2)

    # Calcular ángulo entre ambos ojos
    dy = ojo_der[1] - ojo_izq[1]
    dx = ojo_der[0] - ojo_izq[0]
    angulo = math.degrees(math.atan2(dy, dx))
    print(f"Ángulo de inclinación detectado: {angulo:.2f}°")

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
else:
    print("Se detectaron menos de 2 ojos; se omite la rotación.")

cv2.imwrite("resultados/4_imagen_enderezada.jpg", img_rotated)
print("Iris Chavez NC 0032")

# ==========================================
# 5. RECORTE DE LA CARA (CON PADDING)
# ==========================================
gray_rotated = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
faces_rot = face_cascade.detectMultiScale(gray_rotated, scaleFactor=1.1, minNeighbors=5)

if len(faces_rot) > 0:
    (x, y, w, h) = faces_rot[0]

p = 20  # Relleno (padding) en píxeles
y1 = max(0, y - p)
y2 = min(img_rotated.shape[0], y + h + p)
x1 = max(0, x - p)
x2 = min(img_rotated.shape[1], x + w + p)

crop = img_rotated[y1:y2, x1:x2]
cv2.imwrite("resultados/5_recorte_cara.jpg", crop)
print("Iris Chavez NC 0032")

# ==========================================
# 6. REDIMENSIONAMIENTO DE IMÁGENES
# ==========================================
tamano_objetivo = (224, 224)
metodo = cv2.INTER_AREA if crop.shape[0] > tamano_objetivo[0] else cv2.INTER_LINEAR

img_resized = cv2.resize(crop, tamano_objetivo, interpolation=metodo)
cv2.imwrite("resultados/6_redimensionada_224x224.jpg", img_resized)
print("Iris Chavez NC 0032")

# ==========================================
# 7. NORMALIZACIÓN
# ==========================================
norm_img = np.zeros(tamano_objetivo)
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite("resultados/7_normalizada.jpg", norm_img)

# ==========================================
# MOSTRAR TODAS LAS ETAPAS EN VENTANAS CHICAS
# ==========================================
mostrar_con_etiqueta(img_color, "0. Original (beyonce.jpg)", 560, 315)
mostrar_con_etiqueta(canal_verde, "1. Canal Verde", 560, 315)
mostrar_con_etiqueta(img_gray, "2. Escala de Grises", 560, 315)
mostrar_con_etiqueta(img_deteccion, "3. Deteccion Rostro y Ojos", 560, 315)
mostrar_con_etiqueta(img_rotated, "4. Imagen Enderezada", 560, 315)
mostrar_con_etiqueta(crop, "5. Recorte Cara", 350, 350)
mostrar_con_etiqueta(img_resized, "6. Redimensionada 224x224", 300, 300)
mostrar_con_etiqueta(norm_img, "7. Normalizada", 300, 300)

cv2.waitKey(0)
cv2.destroyAllWindows()
print("¡Listo! Todas las imágenes se guardaron en la carpeta 'resultados/'.")
print("Iris Chavez NC 0032")