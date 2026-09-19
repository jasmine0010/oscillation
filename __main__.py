import argparse
from . import generate_figure


def main():
    p=argparse.ArgumentParser(description='Generate all eight Huang-style PSP panels for a UTC interval.')
    p.add_argument('start',help='Inclusive ISO UTC start, e.g. 2023-09-27T14:45:00Z')
    p.add_argument('end',help='Exclusive ISO UTC end, e.g. 2023-09-27T18:45:00Z')
    p.add_argument('--output-dir')
    p.add_argument('--data-dir')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--context-padding-hours',type=float)
    p.add_argument('--wavelet-support-period-s',type=float,nargs=2,metavar=('MIN','MAX'),
                   help='Measured time padding for CoI support; does not truncate the spectrum (e.g. 0.25 180).')
    p.add_argument('--trajectory-padding-hours',type=float,default=20)
    p.add_argument('--formats',nargs='+',choices=['png','pdf','svg'],default=['png','pdf','svg'])
    p.add_argument('--beta-convention',choices=['author','cdf'],default='author')
    p.add_argument('--label')
    p.add_argument('--paper-limits',action=argparse.BooleanOptionalAction,default=None)
    args=vars(p.parse_args())
    result=generate_figure(**args)
    for format in args['formats']:
        print(result.files[format])


if __name__=='__main__':
    main()
