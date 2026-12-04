"""A crow opening the near wing. Each flight feather has two unequal vanes."""
import math

import numpy as np

from charcoal import curve, oval, points


def draw(s):
    r=s.r
    s.ground(305,646,105,11,.38)
    s.haze(243,649,43,3.6,.34)
    s.haze(324,638,33,3.0,.24)

    def plume(root, tip, breadth, bow, base, *, sheen=.14, count=28, shaft=True, lean=.64, slot=0):
        # Axis bends under its own length. Barbs spring from the rachis toward the tip.
        origin=np.array(root,dtype=float)
        delta=np.array(tip,dtype=float)-origin
        normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
        length=np.linalg.norm(delta)
        def axis(t):
            return origin + t*delta + 4*t*(1-t)*bow*normal
        def wide(t):
            if length<155 and not slot:
                profile=[.12,.59,.88,.99,1,.91,.52,0]
            else:
                profile=[.12,.62,.94,1,.86,.67,.37,0]
            return breadth*np.interp(t,[0,.15,.40,.63,.79,.90,.97,1],profile)
        def vane(t,side):
            # Emargination narrows the outer primaries sharply past the overlap.
            notch = np.interp(t,[0,.51,.67,.78,.96,1],[0,0,.20,.93,1,1])
            taper = 1-slot*notch*(1 if side>0 else .68)
            p=axis(t)+normal*wide(t)*taper*(lean if side>0 else lean-1)
            # A slightly oblique end even on the broad, rounded arm feathers.
            if side<0:
                p-=delta*.019*math.sin(math.pi*t**5)
            return p
        ts=np.linspace(0,1,19)
        p=[vane(t,1) for t in ts]+[vane(t,-1) for t in ts[-2:0:-1]]
        m=axis(.52)
        rot=math.degrees(math.atan2(delta[1],delta[0]))
        if length<155 and not slot:
            margin=[vane(t,1)+normal*1.3 for t in np.linspace(.55,.97,16)]
            s.drag(margin,3.4,.43)
        s.mass(p,base,model=.075,softness=.52,broken=.036,
               pools=[(*(m+normal*breadth*.12),length*.38,breadth*.23,-sheen,rot),
                      (*vane(.76,-1),length*.21,breadth*.14,.075,rot)])
        for _ in range(count):
            t=r.uniform(.05,.91)
            side=r.choice([-1,1])
            dt=r.uniform(.047,.16)
            stop=min(.983,t+dt)
            a=axis(t)+normal*r.uniform(-.5,.5)
            b=vane(stop,side)
            mid=.54*a+.46*b+.009*delta
            v=np.clip(base-sheen+r.uniform(-.11,.16),.06,.97)
            s.line([a,mid,b],r.uniform(.36,.95),v)
        if shaft:
            a,b = r.uniform(.10,.26), r.uniform(.62,.90)
            s.line([axis(t) for t in np.linspace(a,b,8)],max(.48,breadth*.04),max(.08,base-sheen-.12))
            s.line([axis(t)+normal*.75 for t in np.linspace(a+.06,b-.07,6)],.65,min(.96,base+.045))
        if slot:
            # An edge can disappear where the flat of the vane catches the sky.
            s.drag([vane(t,-1) for t in np.linspace(.62,.96,17)],.93,.61)
            s.drag([vane(t,1) for t in np.linspace(.70,.88,12)],.85,-.38)
        elif length<155:
            turn=[vane(t,1) for t in np.linspace(.69,1,12)]
            turn+=[vane(t,-1) for t in np.linspace(.99,.84,8)]
            s.drag(turn,.95,r.uniform(.18,.48))
            s.drag([axis(t) for t in np.linspace(r.uniform(.36,.52),r.uniform(.66,.86),12)],
                   .84,-r.uniform(.13,.37))

    def plumage(p,base,pools,flow,count,length,width=1):
        patch=s.mass(p,base,model=.17,pools=pools,softness=.95,broken=.045)
        patch.grain(count,flow,length,width,scatter=12,curl=.16,contrast=.14,
                    light=.38,bunch=3,fringe=.50)
        return patch

    # Rectrices project beyond the folded far wing, slightly uneven at the ends.
    for start,end,wide,bow,d in [
        ((319,495),(469,615),29,-4,.77),((332,494),(487,614),29,-4,.74),
        ((339,486),(504,607),28,-6,.76),((347,481),(506,596),25,-6,.68),
        ((338,487),(487,599),27,-5,.70)]:
        plume(start,end,wide,bow,d,sheen=.13,count=38,lean=.53)

    # Far tarsus is raised by perspective and overlapped by the belly feathers.
    def leg(path,base,pools):
        return s.mass(path,base,model=.20,pools=pools,softness=.62,broken=.044)
    leg("298,513 315,517 321,541 324,557 324,568 320,579 321,604 323,623 332,630 328,634 318,631 313,624 312,606 309,580 307,571 307,559 303,545",
        .59,[(319,605,3,23,-.17),(316,562,7,8,.24)])
    def foot(path, width, dark):
        # Three toes forward, one behind; a separate taper describes the horny claw.
        p=points(path)
        s.line(p,width+1.5,dark,1.0)
        s.line([(x-.45,y-.76) for x,y in p],width*.58,dark-.25)
        dx,dy=p[-1][0]-p[-2][0],p[-1][1]-p[-2][1]
        norm=max(1,math.hypot(dx,dy)); dx,dy=dx/norm,dy/norm
        x,y=p[-1]
        s.line([(x-dx*2,y-dy*2),(x+dx*3,y+dy*3+.3),(x+dx*6,y+dy*5+3.5)],1.8,dark+.025)
    for p,w in [("325,627 334,625 342,625 349,628",3.5),
                ("319,627 307,628 298,627 289,629",4.0),
                ("319,629 310,633 297,635 286,635",4.6),
                ("319,629 317,635 312,639 302,641",3.6)]:
        foot(p,w,.77)

    leg("257,504 277,512 280,530 278,549 274,560 273,570 267,581 261,605 256,626 258,635 255,641 248,642 245,637 246,628 251,612 257,586 260,572 257,561 258,552 252,531",
        .70,[(259,607,3,24,-.18,14),(268,563,6,7,.16),(254,628,4,6,-.10)])
    for cx,cy,ang,w in [(253,618,-.22,6),(262,580,-.22,6),(318,601,.05,5)]:
        for i in range(9):
            x=cx+i*ang*2.5; y=cy+i*2.5
            s.line([(x-w*.55,y),(x-.4,y+1.05),(x+w*.43,y+.53)],r.uniform(.6,1.12),r.uniform(.40,.66))
    for p,w in [("251,636 260,633 271,633 282,637",4.8),
                ("249,638 238,638 226,634 215,634 209,637",4.6),
                ("250,639 238,644 227,646 213,646 202,648",5.7),
                ("251,640 248,646 240,650 229,653 223,655",4.7)]:
        foot(p,w,.91)
    for x,y in [(238,642),(226,645),(217,646),(240,637),(228,635),(246,646),(232,652)]:
        s.line([(x-1,y-2),(x,y-.2),(x+1.2,y+.6)],.95,.42)

    # Trunk: breast over the legs and an ellipsoidal belly running into the tail.
    plumage("192,399 208,384 237,379 261,391 281,409 312,417 342,431 368,455 388,479 403,501 420,521 426,532 406,541 377,546 345,546 327,552 302,555 279,550 263,541 241,534 218,520 200,497 185,468 177,445 180,420",
         .73,[(196,437,24,45,-.20,-17),(233,481,26,43,-.14,-32),
              (276,500,37,25,.06),(319,531,54,14,.20,12),(385,516,52,20,.10,22),
              (254,422,38,25,.18,22)],
         [(193,432,79),(203,476,59),(249,508,38),(292,528,30),(346,525,24),(380,501,35)],2700,15,1.22)
    # Trouser feathers drape past the actual intertarsal joint.
    for x,y,a in [(263,531,81),(309,535,66)]:
        for _ in range(33):
            xx,yy=x+r.uniform(-9,9),y+r.uniform(-8,5)
            angle=math.radians(a+r.gauss(0,14)); d=r.uniform(11,26)
            s.line([(xx,yy),(xx+math.cos(angle)*d*.65,yy+math.sin(angle)*d*.66),
                    (xx+math.cos(angle-.14)*d,yy+math.sin(angle-.14)*d)],
                   r.uniform(1.4,3.2),r.uniform(.50,.83))
    # Far folded wing is a quiet plane extending down the back.
    for a,b,w,k,d in [
        ((316,437),(473,569),24,-10,.78),((313,431),(463,557),27,-9,.74),
        ((311,430),(451,547),30,-5,.68),((303,432),(429,534),36,-5,.68),
        ((300,440),(401,519),37,-4,.66)]:
        plume(a,b,w,k,d,sheen=.11,count=28)

    # Wing membrane sets the open gesture, then the secondaries close the trailing edge.
    plumage("279,432 287,400 292,357 297,304 309,253 322,216 342,200 363,214 385,243 414,266 447,279 469,294 464,314 446,336 426,362 397,387 364,413 327,434 301,445",
         .66,[(324,267,23,53,-.24,16),(304,363,14,52,-.17,7),
              (396,330,50,35,.13,-36)],[(303,363,-79),(322,264,-67),(394,314,-25)],740,13,1.05)
    # Inner flight feathers have broad rounded vanes, unlike the slotted outer hand.
    for a,b,w,k,d in [
        ((304,389),(401,385),35,8,.80),((305,377),(423,373),37,5,.79),
        ((307,362),(445,355),38,2,.80),((309,346),(456,337),40,-2,.78),
        ((312,330),(478,316),40,-3,.81),((313,312),(491,291),42,-4,.79),
        ((314,296),(512,258),40,-3,.78)]:
        plume(a,b,w,k,d,sheen=.15,count=44,lean=.55)
    # The outer hand opens like fingers. Tips are offset longitudinally and laterally.
    for a,b,w,k,d in [
        ((323,274),(535,219),40,-10,.80),((321,262),(546,169),40,-15,.84),
        ((321,249),(527,124),39,-19,.80),((320,243),(494,90),37,-22,.79),
        ((319,237),(451,63),34,-20,.82),((319,237),(405,56),31,-13,.83),
        ((315,247),(358,82),25,-6,.75)]:
        plume(a,b,w,k,d,sheen=.18,count=89,lean=.60,slot=.56)

    # Coverts overlap the flight-feather roots in irregular, foreshortened rows.
    # The primary coverts turn around the wrist; those of the ulna run transversely.
    for a,b,w,k,d in [
        ((317,267),(345,144),18,-4,.61),((318,258),(369,148),22,-5,.63),
        ((322,255),(391,160),24,-6,.65),((325,258),(414,180),24,-8,.62),
        ((327,266),(429,201),25,-9,.66),((329,275),(437,225),26,-10,.62),
        ((330,287),(445,251),28,-8,.65),((327,298),(444,273),27,-4,.65),
        ((324,310),(438,293),29,0,.64),((321,324),(429,314),29,3,.66),
        ((316,340),(417,332),31,4,.65),((313,355),(404,350),33,6,.65),
        ((307,372),(389,367),31,9,.66),((299,387),(373,385),32,11,.66)]:
        plume(a,b,w,k,d+.055,sheen=.15,count=36,lean=.55)
    # Radius and folded leading edge carry shorter, softer, diffusely lit feathers.
    leading=plumage("276,437 278,409 285,385 289,353 291,318 295,279 304,246 316,216 330,193 337,188 336,205 328,231 329,251 341,270 348,289 354,310 354,334 348,354 338,376 330,397 315,419 297,438",
        .55,[(312,247,11,41,-.25,17),(304,307,10,33,-.15),(335,321,14,29,.15),
             (299,410,17,22,.19)],[(289,395,-73),(300,340,-73),(310,275,-72),
             (321,220,-69),(337,274,12),(342,326,18),(322,372,39)],1250,11,1.1)
    # Lesser coverts marked as tufted groups; their free edges almost vanish in places.
    for _ in range(180):
        y=r.uniform(259,398)
        x=r.uniform(300,351)
        ix,iy=int(x*2-leading.lo[0]),int(y*2-leading.lo[1])
        if 0<=iy<leading.mask.shape[0] and 0<=ix<leading.mask.shape[1] and leading.mask[iy,ix]>.8:
            d=r.uniform(3,10)
            s.line([(x-1,y-2),(x+d*.35,y+.8),(x+d,y+r.uniform(-.6,2))],
                   r.uniform(.45,1.35),r.uniform(.37,.71))
    for a,b,w,k,d in [
        ((312,276),(340,231),12,-3,.57),((315,277),(349,247),13,-2,.66),
        ((316,287),(354,256),16,-3,.65),((315,299),(361,278),16,-3,.67),
        ((318,310),(363,289),14,-1,.64),((319,321),(362,306),20,0,.69),
        ((317,335),(367,322),18,2,.65),((313,345),(363,335),14,3,.69),
        ((314,360),(357,353),21,4,.66),((306,377),(345,371),19,5,.69)]:
        plume(a,b,w,k,d,sheen=.09,count=15)
    # Glaze the shoulder-side of the coverts together as the plane turns away.
    s.hatch("308,280 325,311 329,343 309,383","322,272 346,306 347,337 332,369",
            20,2.6,.25,(.32,.90))
    # Shoulder, scapulars and neck obscure the attachment, without cutting the wing off.
    plumage("234,379 252,382 269,392 282,404 296,416 318,424 342,442 361,461 368,479 350,479 334,473 314,472 287,457 263,446 240,438",
        .64,[(277,411,33,12,-.18,35),(315,452,33,14,.15,25)],
        [(257,402,42),(285,424,36),(333,454,35)],740,14,1.01)

    # Nape, domed crown and throat are one continuous velvet mass.
    head=plumage("145,383 149,370 159,355 177,345 198,342 215,343 233,350 247,363 256,381 263,397 276,412 289,423 296,434 280,435 295,450 277,445 282,455 264,449 261,459 245,452 237,460 227,452 218,459 210,449 203,454 195,440 182,430 172,415 160,403 146,395",
        .78,[(175,353,26,12,-.25,-14),(207,351,20,11,-.13,12),(195,380,23,13,-.13),
             (229,374,16,22,-.15,-21),(174,405,27,16,.19,23),
             (222,422,30,17,.12,26),(254,428,26,15,-.09,30)],
        [(150,380,-40),(168,357,-17),(208,351,15),(238,367,43),(197,386,16),
         (208,404,39),(247,412,45),(221,437,58),(266,438,34)],1550,9,.95)
    # Black-bird eye, a small glossy orb, with a break in the lid toward the light.
    s.mass(oval(182,376,11,8.7,-12),.53,model=.14,softness=1.15)
    s.mass("172,376 175,372 181,370 187,370 191,373 189,378 185,382 178,382 174,380",
           .80,model=.07,softness=.42,pools=[(186,378,4,3,-.15)])
    s.dab(181.8,375.6,4.65,5.0,.98,-12)
    s.line("170,377 174,372 180,369 185,369 191,372",1.9,.91)
    s.line("174,381 179,383 185,382 190,378",1.08,.36)
    s.dab(180.1,373.0,1.6,1.06,.025,-19)
    s.dab(185.8,378,.64,.46,.21)

    # Two halves of the bill, deep at the nostril and gradually pinching to a single tip.
    s.mass("159,372 160,379 166,388 172,394 159,397 144,397 124,399 101,402 82,408 91,399 107,388 124,380 143,374",
           .62,model=.14,softness=.56,broken=.026,
           pools=[(125,383,24,3.5,-.33,-19),(146,391,16,5,.20,-13)])
    s.mass("83,408 95,404 118,399 142,394 165,389 168,394 157,402 140,406 122,407 100,407",
           .80,model=.105,softness=.53,broken=.026,
           pools=[(119,405,23,2.5,-.24,-5)])
    s.line("83,408 98,402 124,396 143,393 158,389 167,388",1.58,.95)
    s.line("92,399 106,389 122,382 139,377",1.2,.29)
    s.mass(oval(147,382.5,5.7,2.0,-15),.87,model=.06,softness=.52)
    # Nasal bristles comb forward over the base of the culmen.
    for _ in range(65):
        x,y=r.gauss(159,3.7),r.gauss(382,3.5)
        d=r.uniform(3.2,14)
        s.line([(x+3,y-1),(x,y),(x-d,y+d*r.uniform(.02,.25))],
               r.uniform(.42,1.0),r.uniform(.49,.86))
    # Gestures long enough to cross individual feathers give the wing a continuous turn.
    for a,b,n,w,d in [
        ("286,400 290,382 292,358 291,341","303,393 310,365 312,338 307,322",15,.95,-.36),
        ("311,273 316,242 324,217 331,203","316,281 321,249 332,224 337,199",13,1.12,.45),
        ("304,413 324,397 340,380 355,366","319,419 344,399 364,384 376,374",16,1.15,.39),
        ("276,403 287,413 308,424 325,438","272,414 286,424 302,436 319,448",18,.85,-.37),
        ("192,430 198,453 211,470 226,484","203,439 215,458 231,478 248,485",20,.85,-.38),
        ("225,449 234,470 250,485 268,497","251,456 261,478 280,493 299,497",17,1.17,.42),
        ("289,499 303,516 326,526","308,488 329,507 354,516",15,1.10,.34),
        ("170,354 185,348 199,348 207,351","181,364 196,358 208,359 220,363",13,.73,-.39),
        ("200,389 208,396 221,398 235,406","201,398 210,406 223,411 237,421",15,.68,.42),
        ("174,403 184,411 195,423 198,435","190,404 199,416 213,432 216,443",14,.68,-.30)]:
        s.hatch(a,b,n,w,d)
    s.lines(["103,388 118,382 130,379","165,350 179,345 193,344",
             "186,472 194,487 205,501","230,526 244,534 256,538"],.87,.60)
    for x,y in [(216,634),(205,648),(224,655),(278,635),(289,630),(299,641)]:
        s.line([(x+3,y-1),(x,y-.6),(x-2,y+1),(x-4.4,y+4.4)],1.25,.92)
    # Some rectrices and the more distant toes dissolve into rubbing. Fragments of
    # edge and shaft carry their direction on into the unworked paper.
    s.wipe(490,605,43,21,.65,27)
    s.wipe(323,634,25,8,.29)
    s.wipe(477,312,17,19,.25,-43)
    for p,w,v in [("416,549 436,567 457,581 478,597",1.05,.53),
                  ("439,558 460,572 482,587 499,598",.8,.38),
                  ("449,595 467,610 478,616",.71,.31),
                  ("297,632 304,629 311,629",1.15,.62)]:
        s.line(p,w,v)
