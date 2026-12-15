"""Trabajo practico 1 - Manejo de Datos y visualizacion"""

""" INTEGRANTES:
    Joaquín Ezequiel Quintana (LU 1356/23)
    Jazmín Celeste Goncalves (LU 964/24)
    Ángeles Vera (LU 1309/23)
"""
""" El objetivo de este trabajo es analizar la relacion entre la cantidad de establecimientos educativos y el empleo en Argentina"""
""" Mediante consultas de SQL filtramos la informacion necesaria y realizamos el analisis propuesto en el TP"""
""" Ademas, utilizamos las herramientas de matplotlib para realizar graficos y visualizacion para comprender mejor las relaciones."""

import pandas as pd
import duckdb as dd
import matplotlib.pyplot as plt
import numpy as np


## Cargamos todos los Datasets para Limpiarlos
establecimientos_educativos = pd.read_excel('TablasOriginales/2022_padron_oficial_establecimientos_educativos.xlsx', skiprows=6)
Establecimientos_productivos_original = pd.read_csv('TablasOriginales/Datos_por_departamento_actividad_y_sexo.csv')
padron = pd.read_excel('TablasOriginales/padron_poblacion.xlsX', skiprows=12)


#%%
#Creamos la tabla departamento

Departamento = """
SELECT DISTINCT in_departamentos AS Id_departamento, UPPER(Departamento) AS Departamento, provincia_id AS Id_provincia
FROM Establecimientos_productivos_original;
"""
Departamento = dd.sql(Departamento).df()

# %%
#Creamos la tabla provincia

Provincia = """
SELECT DISTINCT provincia_id AS Id_provincia,
UPPER(provincia) AS Provincia
FROM Establecimientos_productivos_original;
"""

Provincia = dd.sql(Provincia).df()


#%%
#Creamos tabla nivel_educativo

nivel_educativo = pd.DataFrame({
    'Id_nivel': [0, 1, 2],
    'Nivel': ['Jardín', 'Primario', 'Secundario']
})
# %%

# Limpiamos tabla establecimientos_educativos
ee = """
SELECT Jurisdicción,Departamento, CAST(LEFT(CAST("Código de localidad" AS VARCHAR), LENGTH(CAST("Código de localidad" AS VARCHAR))-3) AS INTEGER) AS Id_departamento,
Departamento, Común, "Nivel inicial - Jardín maternal" AS Inicial,
"Nivel inicial - Jardín de infantes" AS Maternal, Primario, Secundario
FROM establecimientos_educativos;
"""
ee = dd.sql(ee).df()

EE = """
SELECT CASE 
        WHEN Id_departamento = 6218 THEN 6217
        ELSE Id_departamento
        END AS Id_departamento, Jurisdicción,Departamento,
      SUM(CASE WHEN Inicial = '1' OR Maternal = '1' THEN 1 ELSE 0 END) AS Cant_jardines,
      SUM(CASE WHEN Primario = '1' THEN 1 ELSE 0 END) AS Cant_primarias,
      SUM(CASE WHEN Secundario = '1' THEN 1 ELSE 0 END) AS Cant_secundarias

FROM ee 
GROUP BY Id_departamento,Jurisdicción,Departamento;
      """
EE = dd.sql(EE).df()


EE_limpio = """
SELECT 
    CASE 
        WHEN ee.Departamento LIKE 'Comuna%' THEN d.Id_departamento
        ELSE ee.Id_departamento
    END AS Id_departamento,
    ee.Cant_jardines,
    ee.Cant_primarias,
    ee.Cant_secundarias
FROM EE ee
LEFT JOIN Departamento d
  ON ee.Departamento LIKE 'Comuna%'         
 AND UPPER(d.Departamento) = UPPER(ee.Departamento)
 
ORDER BY Id_departamento
"""
EE_limpio = dd.sql(EE_limpio).df()

# %%

# Tabla TIENEN (relación entre departamento y nivel educativo)

tienen = """
SELECT 
    Id_departamento,
    '1' AS Id_nivel,
     Cant_jardines AS Cantidad
FROM EE_limpio

UNION ALL

SELECT 
    Id_departamento,
    '2' AS Id_nivel,
    Cant_primarias AS Cantidad
FROM EE_limpio

UNION ALL

SELECT 
    Id_departamento,
    '3' AS Id_nivel,
    Cant_secundarias AS Cantidad
FROM EE_limpio

ORDER BY Id_departamento, Id_nivel ASC;
        """
        
tienen = dd.sql(tienen).df()

#%%    

# Tabla establecimientos productivos

Establecimientos_productivos= """
SELECT
    in_departamentos AS Id_departamento,
    clae6 AS Clae6,
    SUM(CASE WHEN genero = 'Varones' THEN Empleo ELSE 0 END) AS Empleo_varones,
    SUM(CASE WHEN genero = 'Mujeres' THEN Empleo ELSE 0 END) AS Empleo_mujeres,
    empresas_exportadoras
FROM Establecimientos_productivos_original
WHERE anio = '2022'
GROUP BY Clae6, Id_departamento, empresas_exportadoras;
"""
Establecimientos_productivos = dd.sql(Establecimientos_productivos).df()

# %%
# padron con rangos como filas


padron = padron.iloc[:, [1, 2]]
#selecciono las columna 1 y 2
columna1 = padron.iloc[:, 0]
columna2 = padron.iloc[:, 1]


areas = []
rangos = []
casos = []


area_actual = None


for i in range(len(columna1)):
    celda1 = columna1[i]
    celda2 = columna2[i]

    if "AREA" in str(celda1):
        area_actual = str(celda1)[-5:]    
        nombre_actual = celda2             
        continue                           

    if str(celda1) == "Total":
        area_actual = None
        continue

    if area_actual is not None and str(celda1).isdigit():
        edad = int(celda1)

       
        if edad <= 5:
            rango = "0-5"
        elif edad <= 12:
            rango = "6-12"
        elif edad <= 17:
            rango = "13-17"
        else:
            rango = "18+"

        
        areas.append(area_actual)
        rangos.append(rango)
        casos.append(int(celda2))

padron_limpio = pd.DataFrame({"Id_departamento": areas,"Rango": rangos,"Casos": casos})

padron_limpio = padron_limpio.groupby(["Id_departamento", "Rango"], as_index=False)["Casos"].sum()




# %%

#padrón con rango como columnas

padron_final="""
SELECT CAST(
    REPLACE(
           REPLACE(
             REPLACE(CAST(Id_departamento AS VARCHAR),'6218','6217'),
                    '94008','94007'),
                    '94015','94014'
         ) AS INTEGER
       ) AS Id_departamento,
    Rango,
    Casos
FROM padron_limpio
ORDER BY Id_departamento;
"""

padron_final = dd.sql(padron_final).df() 

# %%

#Creamos tabla rango_etario

rango_etario = """
SELECT CASE
        WHEN Rango = '0-5' THEN 0
        WHEN Rango = '6-12' THEN 1
        WHEN Rango = '13-17' THEN 2
        ELSE 3
        END AS Id_rango, Rango  
FROM padron_limpio
GROUP BY Id_rango, Rango
ORDER BY Id_rango;
"""

rango_etario = dd.sql(rango_etario).df() 

# %%
#Tabla distribuidos (relación entre Departamento y Rango etario)

distribuidos ="""
SELECT Id_departamento, Id_rango, Casos
FROM padron_final p
JOIN rango_etario r
ON r.Rango = p.Rango

ORDER BY Id_departamento, Id_rango ASC;

"""

distribuidos = dd.sql(distribuidos).df()


#%%
# EJERCICIOS

# EJERCICIO 1

# Para cada departamento informar la provincia, el nombre del departamento,
# la cantidad de Establecimientos Educativos (EE) de cada nivel educativo,
# considerando solamente la modalidad común, y la cantidad de habitantes con
# edad correspondiente al nivel educativos listado. El orden del reporte debe ser alfabético por provincia
# y dentro de las provincias descendente por cantidad de escuelas primarias.

query1 = """
SELECT 
    p.Provincia,
    d.Departamento, 
    SUM(CASE WHEN ee.Id_Nivel = 1 THEN ee.Cantidad ELSE 0 END) AS Jardines,
    SUM(CASE WHEN pe.Id_rango = 0 THEN pe.Casos ELSE 0 END) AS Poblacion_Jardin,
    SUM(CASE WHEN ee.Id_Nivel = 2 THEN ee.Cantidad ELSE 0 END) AS Primarias,
    SUM(CASE WHEN pe.Id_rango = 1 THEN pe.Casos ELSE 0 END) AS Poblacion_Primaria,
    SUM(CASE WHEN ee.Id_Nivel = 3 THEN ee.Cantidad ELSE 0 END) AS Secundarios,
    SUM(CASE WHEN pe.Id_rango = 2 THEN pe.Casos ELSE 0 END) AS Poblacion_Secundario
FROM tienen ee
JOIN Departamento d
  ON ee.Id_departamento = d.Id_departamento
JOIN Provincia p
  ON d.Id_provincia = p.Id_provincia
JOIN distribuidos pe
  ON d.Id_departamento = pe.Id_departamento

GROUP BY p.Provincia, d.Departamento
ORDER BY Provincia ASC, Primarias DESC;
"""

query1 = dd.sql(query1).df()

# %%

# EJERCICIO 2

# Para cada departamento informar la provincia, el nombre del departamento y
# la cantidad de empleados totales en ese departamento, para el año 2022. El
# orden del reporte debe ser alfabético por provincia y, dentro de las provincias,
# descendente por cantidad de empleados.


query2 = """
SELECT 
     p.Provincia,
     d.Departamento,
     SUM(Empleo_varones+Empleo_mujeres) AS 'Cantidad Total de empleados en 2022'
FROM Establecimientos_productivos EP
JOIN Departamento d
ON EP.Id_departamento =  d.Id_departamento
JOIN Departamento pd
ON pd.Id_departamento = d.Id_departamento
JOIN Provincia p
ON pd.Id_provincia = p.Id_provincia

GROUP BY d.Departamento, p.Provincia
ORDER BY Provincia ASC, "Cantidad Total de empleados en 2022" DESC;


"""
query2 = dd.sql(query2).df()

# %%

# EJERCICIO 3

# Para cada departamento, indicar provincia, nombre del departamento,
# cantidad de empresas exportadoras que emplean mujeres (en 2022),
# cantidad de EE (de modalidad común) y población total. Ordenar por
# cantidad de EE descendente, cantidad de empresas exportadoras
# descendente, nombre de provincia ascendente y nombre de departamento
# ascendente. No omitir departamentos sin EE o exportadoras con empleo
# femenino.


query3 = """
SELECT 
    p.Provincia,
    d.Departamento,
    ep.Cant_Expo_mujeres,
    ee.Cant_EE,
    pa.Poblacion
FROM Departamento d
JOIN Provincia p
  ON d.Id_provincia = p.Id_provincia
LEFT JOIN (
    SELECT Id_departamento, 
           SUM(CASE WHEN Empleo_mujeres > 0 THEN Empresas_exportadoras ELSE 0 END) AS Cant_Expo_mujeres
    FROM Establecimientos_productivos
    GROUP BY Id_departamento
) ep
  ON d.Id_departamento = ep.Id_departamento
LEFT JOIN (
    SELECT Id_departamento, SUM(Cantidad) AS Cant_EE
    FROM tienen
    GROUP BY Id_departamento
) ee
  ON d.Id_departamento = ee.Id_departamento
LEFT JOIN (
    SELECT Id_departamento, SUM(Casos) AS Poblacion
    FROM distribuidos
    GROUP BY Id_departamento
) pa
  ON d.Id_departamento = pa.Id_departamento
ORDER BY Cant_EE DESC, Cant_Expo_mujeres DESC, p.Provincia ASC, d.Departamento ASC;


"""
query3 = dd.sql(query3).df()

#%%
#EJERCICIO 4

# Según los datos de 2022, para cada departamento que tenga una cantidad
# de empleados mayor que el promedio de los puestos de trabajo de los
# departamentos de la misma provincia, indicar: provincia, nombre del
# departamento, los primeros tres dígitos del CLAE6 que más empleos genera,
# (si no tiene 6 dígitos, agregar un 0 a la izquierda) y la cantidad de empleos en
# ese rubro.


#Tabla que devuelve el promedio de empleados por provincia
promedio_prov = """
SELECT 
    d.Id_provincia,
    AVG((ep.Empleo_varones + ep.Empleo_mujeres)) AS promedio
FROM Establecimientos_productivos ep
JOIN Departamento d
  ON ep.Id_departamento = d.Id_departamento
GROUP BY d.Id_provincia
ORDER BY d.Id_provincia ASC;
"""
promedio_prov = dd.sql(promedio_prov).df()


#Tabla que devuelve el departamento con mayor cantidad de puestos de empleo
max_depto = """
SELECT 
    Id_departamento,
    MAX(Empleo_varones + Empleo_mujeres) AS max_empleo
FROM Establecimientos_productivos
GROUP BY Id_departamento;
"""
max_depto = dd.sql(max_depto).df()


query4 = """
SELECT
    p.Provincia,
    d.Departamento,
    LEFT(LPAD(CAST(ep.Clae6 AS TEXT), 6, '0'),3) AS Clae3,
    (ep.Empleo_varones + ep.Empleo_mujeres) AS Cant_empleo
FROM Establecimientos_productivos ep
JOIN Departamento d
  ON d.Id_departamento = ep.Id_departamento
JOIN Provincia p
  ON d.Id_provincia = p.Id_provincia
JOIN promedio_prov pp
ON d.Id_provincia = pp.Id_provincia
JOIN max_depto m
  ON ep.Id_departamento = m.Id_departamento
 AND (ep.Empleo_varones + ep.Empleo_mujeres) = m.max_empleo
WHERE (ep.Empleo_varones + ep.Empleo_mujeres) > pp.promedio
ORDER BY p.Provincia, d.Departamento;

"""

query4 = dd.sql(query4).df()

#%%

# GRAFICO 1

# Cantidad de empleados por provincia, para 2022. Mostrarlos ordenados de
# manera decreciente por dicha cantidad.


# Agrupamos los datos por provincia y descartamos la columna Departamento para sumar la cantidad de empleados
empleados2022 = query2.drop(columns=['Departamento']).groupby('Provincia').sum()

empleados2022 = empleados2022.sort_values(by='Cantidad Total de empleados en 2022', ascending=False)
# Creamos el gráfico de barras
fig, ax = plt.subplots()
ax.bar(x= empleados2022.index, height=empleados2022['Cantidad Total de empleados en 2022'])

# Agregamos títulos y rotamos las provincias
ax.set_title('Cantidad de empleados por provincia en 2022')
ax.set_xlabel('Provincia', fontsize='medium')
ax.set_ylabel('Cantidad de empleados', fontsize='medium')
plt.xticks(rotation=90)

plt.show()


# %%
#GRAFICO 2
# Graficar la cantidad de establecimientos educativos (EE) de los
# departamentos en función de la población, separando por nivel educativo y
# su correspondiente grupo etario (identificándolos por colores). Se pueden
# basar en la primera consulta SQL para realizar este gráfico.

# Renombramos las columnas
x_jardin = query1["Poblacion_Jardin"]
y_jardin = query1["Jardines"]

x_primaria = query1["Poblacion_Primaria"]
y_primaria = query1["Primarias"]

x_secundario = query1["Poblacion_Secundario"]
y_secundario = query1["Secundarios"]


# Creamos un scatter plot para cada nivel educativo
plt.figure(figsize=(8,6))
plt.scatter(x_jardin, y_jardin, color='coral', label='Jardines')
plt.scatter(x_primaria, y_primaria, color='lightgreen', label='Primarias')
plt.scatter(x_secundario, y_secundario, color='royalblue', label='Secundarios')

#Agregamos títulos
plt.title("Relación entre población y cantidad de establecimientos educativos por nivel")
plt.xlabel("Población del grupo etario")
plt.ylabel("Cantidad de establecimientos educativos")

plt.legend()
plt.show()

# %%
#GRAFICO 3
# Realizar un boxplot por cada provincia, de la cantidad de EE por cada
# departamento de la provincia. Mostrar todos los boxplots en una misma
# figura, ordenados por la mediana de cada provincia.


# Creamos un nuevo df sin modificar query1 y agregando como columna el total de establecimientos
df = query1.copy()
df['Total_EE'] = df['Jardines'] + df['Primarias'] + df['Secundarios']

# Ordenamos provincias según la mediana de Total_EE
provincias = df.groupby('Provincia')['Total_EE'].median().sort_values().index

#Hacemos una lista de listas por provincia
establecimientos = [df[df['Provincia']==p]['Total_EE'] for p in provincias]

# Graficamos boxplot
fig, ax = plt.subplots(figsize=(12,6))
ax.boxplot(establecimientos, tick_labels=provincias)

#Rotamos los nombres de las provincias y agregamos títulos
ax.set_xticklabels(provincias, rotation=90)
ax.set_ylabel("Cantidad de EE por departamento")
ax.set_xlabel("Provincias")
ax.set_title("Distribución de la cantidad de EE por departamento por provincia")
plt.show()

#%%
#GRAFICO 4
#Relación entre la cantidad de empleados cada mil habitantes (para 2022) y
#de EE cada mil habitantes por departamento.


relacion = """
SELECT 
    q3.Provincia,
    q3.Departamento,
    q3.Cant_EE,
    q3.Poblacion,
    q2."Cantidad Total de empleados en 2022" AS Empleo_total
FROM query3 q3
JOIN query2 q2
  ON q3.Departamento = q2.Departamento
 AND q3.Provincia = q2.Provincia

"""
relacion = dd.sql(relacion).df() 

#calculamos la relacion de EE y Empleo por cada mil habitantes
relacion["EE_por_1000hab"] = (relacion["Cant_EE"] / relacion["Poblacion"]) *1000
relacion["Empleo_por_1000hab"] = (relacion["Empleo_total"] / relacion["Poblacion"]) *1000

x = relacion["EE_por_1000hab"]
y = relacion["Empleo_por_1000hab"]

plt.figure(figsize=(8,6))
plt.scatter(x, y, alpha=0.7, color="teal", label="Departamentos")

# Línea de tendencia
m, b = np.polyfit(x, y, 1)
plt.plot(x, m*x + b, color="red", linewidth=2, label="Tendencia lineal")

r = np.corrcoef(x, y)[0, 1]
plt.text(x.max()*0.7, y.min()*1.05, f"r = {r:.2f}", fontsize=12, color="black")



plt.title("Relación entre empleo y EE por cada 1000 habitantes (2022)")
plt.xlabel("EE por cada 1000 habitantes")
plt.ylabel("Empleo por cada 1000 habitantes")
plt.legend()
plt.grid(True)
plt.show()


#%%
#GRAFICO 5
#Las 5 actividades (Clae6) con mayor y menor proporcion, repectivemente, de empleadas mujeres.
#Incluir la proporcion promedio de empleo femenino.


#primero fitro la tabla original para obtener solo dos columnas con Clae6 y su procentaje
grafico5 = """
SELECT 
    Clae6,
    SUM(Empleo_mujeres) * 1.0 / SUM(Empleo_mujeres + Empleo_varones) AS porcentaje_mujeres
FROM Establecimientos_productivos
GROUP BY Clae6
ORDER BY porcentaje_mujeres DESC
"""
grafico5 = dd.sql(grafico5).df()


grafico5['Clae6'] = grafico5['Clae6'].astype(str)

# Calculo promedio general 
promedio_general = grafico5['porcentaje_mujeres'].mean()

# Seleccion de mayor y menor valor
top5max = grafico5.head(5)
bottom5min = grafico5.tail(5)
data = pd.concat([top5max, bottom5min])

# Grafico
fig, ax = plt.subplots(figsize=(10, 6))


ax.barh(
    data['Clae6'],
    data['porcentaje_mujeres'],
    color=['#4CAF50'] * 5 + ['#F44336'] * 5,
    zorder=3
)

# Linea promedio general
ax.axvline(
    x=promedio_general,
    color='blue',
    linestyle='--',
    linewidth=2,
    label=f'Promedio general ({promedio_general*100:.1f}%)',
    zorder=4
)

# Nombramos los ejes y el grafico
ax.set_xlabel('Proporción de empleo femenino')
ax.set_ylabel('Actividad económica (Clae6)')
ax.set_title('Actividades con mayor y menor porcentaje de empleo femenino en 2022')
ax.legend()
ax.grid(axis='x', linestyle=':', alpha=0.6, zorder=0)
ax.invert_yaxis()

plt.tight_layout()
plt.show()





