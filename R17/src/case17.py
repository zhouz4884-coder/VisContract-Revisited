MAIN="00 Wnative self 10 01 11 V Vone control norm fix0 fix1 fix2 fixctrl full full_repair full_ctrl isolated segment erase directback".split()
LOCAL="induce induce_fixed induce_wrong induce_ctrl block block_fixed block_wrong block_ctrl".split()
SENSITIVE="onlyperson onlylink fixed0 fixed1 anchor0".split()
SMALL="00 Wnative 10 01 11 V Vone full isolated fix0 fix1 fix2 fixctrl".split()
TRANSFER="00 Wnative 10 01 11 V full".split()
NATURAL="00 Wnative self exact monolithic segment isolated full full_repair full_ctrl 11".split()

PANELS={'letter':MAIN,'deep':['00','Wnative','10','01','11','self']+LOCAL+SENSITIVE,
        'number':SMALL,'xfer':SMALL,'offset':TRANSFER,'offset_same':TRANSFER,'boxquery':TRANSFER,
        'image':SMALL,'blank':TRANSFER,'natural':NATURAL}
