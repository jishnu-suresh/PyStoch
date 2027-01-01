'''Colours and the logo for the terminal.'''
BOLD = '\033[1m'
TGREEN = '\033[32m'
TRED = '\033[31m'
TCYAN = '\033[36m'
TYELLOW = '\033[33m'
ENDC = '\033[m'


def ascii_art():
    print(r"  ____        ____  _             _     ")
    print(r" |  _ \ _   _/ ___|| |_ ___   ___| |__  ")
    print(r" | |_) | | | \___ \| __/ _ \ / __| '_ \ ")
    print(r" |  __/| |_| |___) | || (_) | (__| | | |")
    print(r" |_|    \__, |____/ \__\___/ \___|_| |_|")
    print(r"        |___/                           ")
    print(f"\n{BOLD+TCYAN}Stochastic Gravitational-Wave Background Map-making Pipeline{ENDC}")
    print()
