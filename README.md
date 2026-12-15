# Grade Repetition in Buenos Aires Province / Repitencia escolar en la Provincia de Buenos Aires

🇬🇧 [English](#english) | 🇦🇷 [Español](#español)

---

## English

### Overview
This academic project analyzes grade repetition rates across the municipalities (*partidos*) of Buenos Aires Province, Argentina, using official education indicators for 2012–2022. We complemented them with additional datasets to explore the factors that may influence these rates from different perspectives.

Project developed for *Laboratorio de Datos* (Data Science, FCEN – UBA), first semester 2025.

### Objectives
- Describe how grade repetition varies across municipalities and zones (North, West, South and Interior).
- Compare repetition in primary and secondary school.
- Project secondary-school overage (*sobreedad*) for 2025 using linear regression.
- Explore whether repetition is related to digital points, transfers to municipalities and school councils, the share of state-run schools, and population.

### Data
| Dataset | File | Description |
|---|---|---|
| School trajectory indicators 2012–2022 | `indicadores-proceso-trayectoria-sobreedad-2012_2022.csv` | Process, trajectory and overage indicators for primary and secondary school, by municipality ([Buenos Aires Province open data portal](https://catalogo.datos.gba.gob.ar/dataset/indicadores-de-trayectoria)) |
| Municipality boundaries | `partidos.geojson` | Geometries used for the maps |
| Digital points | `puntos_digitales.csv` | Location of digital points; we kept the active ones in Buenos Aires Province |
| Transfers to school councils | `consejos-escolares.csv` | Amounts transferred to school councils by municipality |
| Transfers to municipalities | `transferencias-municipios.csv` | Amounts transferred to municipalities, including the education funding line |
| Educational establishments | `establecimientos-educativos.csv` | Primary and secondary schools by municipality and sector (state-run / private) |
| Population projections 2010–2025 | `proyecciones-poblacion-2010_2025.csv` | Population by municipality |

### Methodology
1. **Data processing:** variable types, missing values, new columns (`zona`, `mayor_repitencia_primaria`) and averages by year and zone.
2. **Linear regression:** trend of secondary overage in the province and per municipality in the Metropolitan Area, with predictions for 2025 computed from the fitted coefficients (β₀ and β₁).
3. **Geographic visualization:** interactive choropleth map of secondary repetition by municipality (GeoPandas + Plotly), after cleaning the GeoJSON (island districts removed and the codes of Chascomús and Lezama fixed).
4. **Exploratory analysis (2022 data):** repetition vs. digital points, transfers and funding, repetition vs. the share of state-run schools by zone, and population vs. transfers and number of state-run schools.

### Repository structure
```
├── data/            # CSV and GeoJSON files
├── TP_1.ipynb       # Analysis notebook
└── README.md
```

### How to run
```bash
git clone [repo-url]
cd [repo-name]
pip install pandas numpy matplotlib seaborn scikit-learn geopandas plotly formulaic
jupyter notebook TP_1.ipynb
```
The notebook expects the data files in the same folder (or adjust the paths in the loading cells).

### Key findings
- Repetition is much higher in secondary school (mean of about 8.6) than in primary school (about 2.4).
- Secondary-school overage has been falling since 2012. A linear regression projects roughly 17% for 2025 in the province.
- In 2022, transfers to municipalities, transfers to school councils and digital points showed no clear relationship with repetition. Most municipalities have 0 or 1 digital points, so there is little variation to compare.
- There is a small association between repetition and the share of state-run schools in the North, South and West zones, but not in the Interior.
- Population is closely related to the transfers a municipality receives and to its number of state-run schools.

### Conclusion
Focusing on 2022 data, we found a small association between grade repetition and the share of state-run schools in the North, South and West zones of Buenos Aires Province, but not in the Interior. Transfers to municipalities, transfers to school councils and the number of digital points showed no clear relationship with repetition. A likely reason is that digital points barely vary across municipalities (most have none or one). In contrast, population size is closely linked to both the transfers a municipality receives and its number of state-run schools. Repetition is also much higher in secondary school than in primary school, and secondary-school overage has been falling since 2012, with a linear projection of roughly 17% for 2025.

These results describe associations, not causal effects. Other factors we did not include, such as teacher capacity, socioeconomic context and access to transportation, could change these conclusions. Aggregation by municipality may also hide differences between schools.

### Authors
Angeles Vera, Victoria Milagros Carbonel and Giuliana Ferretti – *Laboratorio de Datos*, FCEN – UBA, 1C 2025.

---

## Español

### Descripción
Este proyecto académico analiza las tasas de repitencia escolar en los municipios (partidos) de la Provincia de Buenos Aires, a partir de indicadores educativos oficiales de 2012 a 2022. Lo complementamos con conjuntos de datos adicionales para explorar, desde distintas perspectivas, los factores que pueden influir en estas tasas.

Trabajo realizado para *Laboratorio de Datos* (Ciencias de Datos, FCEN – UBA), primer cuatrimestre de 2025.

### Objetivos
- Describir cómo varía la repitencia entre municipios y zonas (Norte, Oeste, Sur e Interior).
- Comparar la repitencia en primaria y en secundaria.
- Proyectar la sobreedad en secundaria para 2025 mediante regresión lineal.
- Explorar si la repitencia se relaciona con los puntos digitales, las transferencias a municipios y a consejos escolares, el porcentaje de establecimientos estatales y la población.

### Datos
| Dataset | Archivo | Descripción |
|---|---|---|
| Indicadores de trayectoria escolar 2012–2022 | `indicadores-proceso-trayectoria-sobreedad-2012_2022.csv` | Indicadores de proceso, trayectoria y sobreedad en primaria y secundaria, por municipio ([Portal de datos abiertos de la Provincia de Buenos Aires](https://catalogo.datos.gba.gob.ar/dataset/indicadores-de-trayectoria)) |
| Límites de partidos | `partidos.geojson` | Geometrías utilizadas para los mapas |
| Puntos digitales | `puntos_digitales.csv` | Ubicación de los puntos digitales; nos quedamos con los activos de la Provincia de Buenos Aires |
| Transferencias a consejos escolares | `consejos-escolares.csv` | Montos transferidos a consejos escolares por municipio |
| Transferencias a municipios | `transferencias-municipios.csv` | Montos transferidos a municipios, incluido el fondo de financiamiento educativo |
| Establecimientos educativos | `establecimientos-educativos.csv` | Escuelas primarias y secundarias por municipio y sector (estatal / privado) |
| Proyecciones de población 2010–2025 | `proyecciones-poblacion-2010_2025.csv` | Población por municipio |

### Metodología
1. **Procesamiento de datos:** tipos de variables, datos faltantes, nuevas columnas (`zona`, `mayor_repitencia_primaria`) y promedios por año y zona.
2. **Regresión lineal:** tendencia de la sobreedad en secundaria en la provincia y por municipio del Área Metropolitana, con predicciones para 2025 calculadas a partir de los coeficientes ajustados (β₀ y β₁).
3. **Visualización geográfica:** mapa coroplético interactivo de la repitencia en secundaria por municipio (GeoPandas + Plotly), luego de limpiar el GeoJSON (se eliminaron las islas y se corrigieron los códigos de Chascomús y Lezama).
4. **Análisis exploratorio (datos de 2022):** repitencia vs. puntos digitales, transferencias y fondos; repitencia vs. porcentaje de establecimientos estatales por zona; y población vs. transferencias y cantidad de establecimientos estatales.

### Estructura del repositorio
```
├── data/            # Archivos CSV y GeoJSON
├── TP_1.ipynb       # Notebook de análisis
└── README.md
```

### Cómo ejecutarlo
```bash
git clone [url-del-repo]
cd [nombre-del-repo]
pip install pandas numpy matplotlib seaborn scikit-learn geopandas plotly formulaic
jupyter notebook TP_1.ipynb
```
El notebook espera los archivos de datos en la misma carpeta (o se pueden ajustar las rutas en las celdas de carga).

### Principales hallazgos
- La repitencia es mucho mayor en secundaria (media de alrededor de 8,6) que en primaria (alrededor de 2,4).
- La sobreedad en secundaria viene bajando desde 2012. Una regresión lineal proyecta cerca de 17% para 2025 en la provincia.
- En 2022, las transferencias a municipios, las transferencias a consejos escolares y los puntos digitales no mostraron una relación clara con la repitencia. La mayoría de los municipios tiene 0 o 1 punto digital, por lo que hay poca variación para comparar.
- Hay una leve relación entre la repitencia y el porcentaje de establecimientos estatales en las zonas Norte, Sur y Oeste, pero no en el Interior.
- La población está estrechamente relacionada con las transferencias que recibe cada municipio y con su cantidad de establecimientos estatales.

### Conclusión
Con los datos de 2022, encontramos una leve relación entre la repitencia y el porcentaje de establecimientos estatales en las zonas Norte, Sur y Oeste de la Provincia de Buenos Aires, pero no en el Interior. Las transferencias a municipios, las transferencias a consejos escolares y los puntos digitales no mostraron una relación clara con la repitencia. Una posible razón es que los puntos digitales casi no varían entre municipios (la mayoría tiene 0 o 1). En cambio, la población está estrechamente ligada tanto a las transferencias que recibe cada municipio como a su cantidad de establecimientos estatales. Además, la repitencia es mucho mayor en secundaria que en primaria, y la sobreedad en secundaria viene bajando desde 2012, con una proyección lineal de cerca de 17% para 2025.

Estos resultados describen asociaciones, no efectos causales. Otros factores que no incluimos, como la capacidad docente, el contexto socioeconómico y la accesibilidad al transporte, podrían cambiar las conclusiones. Además, agregar por municipio puede ocultar diferencias entre escuelas.

### Autoras
Angeles Vera, Victoria Milagros Carbonel y Giuliana Ferretti – *Laboratorio de Datos*, FCEN – UBA, 1C 2025.
