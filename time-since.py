import time
import datetime


def time_since(title, date, ref_date):
    ref = datetime.datetime(*ref_date).timestamp()
    then = datetime.datetime(*date).timestamp()
    now = time.time()
    percent = (now - then) / (now - ref) * 100

    half_life = then + (then - ref)
    half_life_date = datetime.datetime.fromtimestamp(half_life)
    half_life_date = half_life_date.strftime('%m-%d-%Y')
    print(title, f'{percent:.2f}%', "     ", half_life_date)


def main():
    time_since('Richelle Dating', (1992, 2, 14), (1968, 5, 7))
    time_since('Richelle Married', (1996, 8, 23), (1968, 5, 7))
    time_since('Evan', (1999, 4, 20), (1968, 5, 7))
    time_since('Cole', (2002, 2, 18), (1968, 5, 7))


if __name__ == '__main__':
    main()
