"""Dispatch later diagnostics through the corrected attention engine. No model outputs are changed in place."""
import sys
import engine4
sys.modules['engine2']=engine4
sys.modules['engine']=engine4
if __name__=='__main__':
    tag=sys.argv[1]
    if tag.startswith('Couple'):
        import couple as module
    elif tag.startswith('Route'):
        import route as module
    elif tag.startswith('Gate'):
        import gates as module
    elif tag.startswith('Residual'):
        import residual as module
    else:raise ValueError(tag)
    module.main()