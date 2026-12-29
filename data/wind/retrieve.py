"""Retrieve the wind records from the Open-Meteo archive and write one CSV file per station.

    python data/wind/retrieve.py [station ...] [--out DIR]

The default output is data/wind/retrieved, so the records used by the article are not overwritten.
The archive may be revised by its provider, in which case the values can differ from them.
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = 'https://archive-api.open-meteo.com/v1/archive?'
STATIONS = {'Seoul': (37.57, 126.98), 'Busan': (35.18, 129.08), 'Jeju': (33.51, 126.52),
            'Gangneung': (37.75, 128.90), 'Mokpo': (34.79, 126.39), 'Daegu': (35.87, 128.60)}
VARIABLES = ('wind_speed_10m', 'wind_gusts_10m', 'wind_direction_10m')


def retrieve(station):
    lat, lon = STATIONS[station]
    query = urllib.parse.urlencode({
        'latitude': lat, 'longitude': lon, 'start_date': '2021-01-01', 'end_date': '2024-12-31',
        'hourly': ','.join(VARIABLES), 'wind_speed_unit': 'ms', 'timezone': 'Asia/Seoul'})
    with urllib.request.urlopen(URL + query, timeout=120) as r:
        hourly = json.load(r)['hourly']
    rows = zip(*(hourly[v] for v in VARIABLES))
    return [row for row in rows if None not in row]         # an hour with a missing value is removed


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('stations', nargs='*', default=list(STATIONS), metavar='station')
    p.add_argument('--out', default=os.path.join(HERE, 'retrieved'))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for station in args.stations:
        rows = retrieve(station)
        with open(os.path.join(args.out, station + '.csv'), 'w', newline='\n') as f:
            f.write(','.join(VARIABLES) + '\n')
            f.writelines(','.join(repr(float(x)) for x in row) + '\n' for row in rows)
        print('%-10s %d hours' % (station, len(rows)))


if __name__ == '__main__':
    main()
