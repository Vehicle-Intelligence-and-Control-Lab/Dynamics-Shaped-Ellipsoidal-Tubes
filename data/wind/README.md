# Wind records

One file per location, with the hourly wind speed at 10 m [m/s], gust speed at 10 m [m/s] and wind
direction at 10 m [degrees]. Each file has 35 064 rows, one per hour from 2021-01-01 00:00 to
2024-12-31 23:00 in the time zone Asia/Seoul. No hour is missing.

| Location | Latitude [°N] | Longitude [°E] | Used in |
|---|---|---|---|
| Gangneung | 37.75 | 128.90 | Examples 2 and 3, and the Example 3 settings of Table 3 |
| Seoul | 37.57 | 126.98 | Table 3 |
| Jeju | 33.51 | 126.52 | Table 3 |
| Busan | 35.18 | 129.08 | not used by Tables 2 and 3 |
| Mokpo | 34.79 | 126.39 | not used by Tables 2 and 3 |
| Daegu | 35.87 | 128.60 | not used by Tables 2 and 3 |

`retrieve.py` repeats the retrieval and lists its arguments. It writes to `data/wind/retrieved` and
does not overwrite the records. The provider may revise the archive, in which case newly retrieved
values can differ from these.

## Source and license

[Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: three variables were
selected and written as CSV without time stamps. No value was changed.

The archive redistributes the ERA5 reanalysis. Generated using Copernicus Climate Change Service
information.

- P. Zippenfenig, *Open-Meteo.com Weather API*, Zenodo, 2023, doi:10.5281/zenodo.7970649.
- H. Hersbach et al., "The ERA5 global reanalysis," *Q. J. R. Meteorol. Soc.*, vol. 146,
  pp. 1999-2049, 2020.
