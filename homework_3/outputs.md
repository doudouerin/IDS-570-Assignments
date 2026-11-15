# Homework 3 model outputs

Generated from the same saved Week 9 train/test JSON files used by both models.

- scikit-learn: `1.5.2`
- Training examples: `15,638`
- Test examples: `3,910`
- TF-IDF features: `16,198`
- TF-IDF settings: `lowercase=True, min_df=5, max_df=0.9`

# L2 score generation

```text
Confusion matrix:
[[1906   75]
 [ 131 1798]]

Classification report:
              precision    recall  f1-score   support

           0      0.936     0.962     0.949      1981
           1      0.960     0.932     0.946      1929

    accuracy                          0.947      3910
   macro avg      0.948     0.947     0.947      3910
weighted avg      0.948     0.947     0.947      3910

ROC AUC: 0.986664
Sparsity diagnostic: 16198 of 16198 coefficients are non-zero
(100.0% non-zero, 0.0% zero)
```

## Top positive-weight words (most predictive of CORE = 1)

```text
trade                +27.5556
merchants            +22.2859
merchant             +17.6244
marchants            +13.4153
marchant             +8.7089
factor               +5.1888
staple               +4.9854
commodities          +4.3283
ship                 +3.1485
buy                  +2.9950
chapman              +2.9565
exchange             +2.9491
goods                +2.9325
ships                +2.7257
money                +2.7011
```

## Top negative-weight words (most predictive of NEG = 0)

```text
god                  -3.1221
power                -1.9278
pope                 -1.8971
rome                 -1.8883
christ               -1.7666
spirit               -1.6501
enemies              -1.6452
gods                 -1.6270
forces               -1.6004
faith                -1.5932
against              -1.5706
vertue               -1.5056
that                 -1.4336
de                   -1.3527
armie                -1.3487
```

## Misclassified chunks

False positives (true NEG, predicted CORE): **75 total**, showing 10.

**[FP] index=17 — P(CORE)=0.764**

> Every such law, therefore, imposes a real tax upon the whole country, not in favor of that particular class of workmen who were injured by our neighbors prohibitions, but of some other class. The case in which it may sometimes be a matter of deliberation, how far, or in what manner, it is proper to restore the free importation of foreign goods, after it has been for some time interrupted, is when particular manufactures, by means of high duties or prohibitions upon all foreign goods which can come into competition with them, have been so far extended as to employ a great multitude of hands.

**[FP] index=28 — P(CORE)=0.621**

> Sir Thomas Smith was elected Treasurer and Gouernor heere, and Master Richard More to be Gouernor of the Iles and Colony there. The first beginning of a Colonie in the Somer Iles, vnder the command of Master Richard More, extracted out of a plot of Master Richard Norwood Surueior, and the relations of diuer's others. MAster More thus finding those three men not onely well and lusty, The arriuall of Master More. but well stored with diuers sorts of prouisions, as an Acre of Corne ready to be gathered, numbers of Pumpions and Indian Beanes, 1612. Sir Thomas Smith Treasurer.

**[FP] index=149 — P(CORE)=0.849**

> A matter of great consequence, where they might haue all matter for shipping (which caused the Great Turke once to prouide here, at an easier charge carried from hence toSues in the bottome of the Red Sea. Sues, then from Alexandria) and here they might both build their Fleets, and be furnished of sustenance, might send at any time to all places in the South (which from Goa cannot be done but with the Monsons) and might cause that no Ship of Moores should lade Pepper, Cinamon, or other commodities at Martauan, Reitau, Iuncalao, Tanassarin, and Queda, for Surat or Mecca, but with custome to them and passe from them.

**[FP] index=192 — P(CORE)=0.797**

> If the two countries are at a great distance, the difference may be very great; because, though the metals naturally fly from the worse to the better market, yet it may be difficult to transport them in such quantities as to bring their price nearly to a level in both. If the countries are near, the difference will be smaller, and may sometimes be scarce perceptible; because in this case the transportation will be easy. China is a much richer country than any part of Europe, and the difference between the price of subsistence in China and in Europe is very great. Rice in China is much cheaper than wheat is any where in Europe.

**[FP] index=231 — P(CORE)=0.581**

> SIr, this strange continuance of the windes in the West and the South, makes mee looke backe into the danger, that both her Maiesties Army and Kingdome haue passed for if Sir Richard Leuison with her Maiesties Fleete had not taken the opportunitie of that winde, which did no more then bring him hether, and giue the rest of the supplies (with great difficultie) their passage from other ports to vs, no doubt by these contrary windes (from that time to this day continuing) all the affaires of her Maiestie here had been in an extreame hazard.

**[FP] index=284 — P(CORE)=0.567**

> some of they be husbandman some artificer for necessity not for abundance they make no weapon of war nor meddle with merchandise they have no servant but be all both free and mutual servant to each other they live perpetual chaste swear not at all nor lie esteem GOD the giver of all good and author of no evil their society be such that one garment one house one food one treasury one get one spend one life be in common to they all careful provide for their sick and hold the elder man in place of parent josephus who himself live among they do more large describe they g g joseph bell jud. lib.2 cap.

**[FP] index=294 — P(CORE)=0.571**

> Sometimes their crabbed Enuy doth inuent, Sometimes they kil with new experiment: For still they er e by custome, or by chance, Ei her by malice, or by ignorance: And (hauing spent prescriptions to each dram) He thinkes alas sure I protected am, If now I see our physicke does no good, Or seeing I haue suckt his purse and blood, If I can tell his friends there is no hope, Or that he must expect deaths fatall scope: Then shall I be discharg'd with credits fee, And to condemne more liues, remaine still free. They shift their compasse to auoyd our scorne, Hiding their actions from the faire-fac'd morne.

**[FP] index=352 — P(CORE)=0.593**

> 8 You shall finde Anile there, if you can procure the herbe that it is made of, either by seed or by plant, to cary into England, you may do well to endeuour to enrich your countrey with the same: but withall learne you the making of the Anile, and if you can get the herbe, you may send the same dry into England, for possibly it groweth here already. 9 Returne home with you all the materials and substances that they die withall in Russia, and also in Persia, that your company may see all.

**[FP] index=396 — P(CORE)=0.663**

> but greater in Italy then in other places: whereby it behooued Princes to open their treasures for the reliefe of their poore subiects, and in particular the Signiory of Venice, who prouiding with singular bounty and affection for the necessity of the people of the Citty, and other their subiects, gaue great guifts to such as brought come to Venice, to prouoke those of forraine countries to (...) the (...), which was afterwards distributed among other Townes of their obedience. The yeare following 1551. did open great warres ouer all Italy, whereof theAn. 1551.

**[FP] index=405 — P(CORE)=0.603**

> whose wages are payed them monethly, from ten to three Rupias. A Rupia is two shillingsOthers say, 2. s. 6. d. others 2. s. 3. d. of our coyne. His Captaines or Mansibdars are to maintaine vpon their allowance, and haue in readinesse at a seuen nights warning, three hundred thousand Horse. The Kings reuenue of his Crown-land, is fiftie Crou of Rupias: euery Crou is one hundred Leckes, and euery Lecke a hundred thousand Rupias: all which in our money is fiftie millions of pounds: a summe incredible, and exceeding that which is said of150. millions of crownes. China.

False negatives (true CORE, predicted NEG): **131 total**, showing 10.

**[FN] index=134 — P(CORE)=0.410**

> At these wordes Theodosius began to speake, and say to Vincent: Behold the whole interpretation, but he permitted the Merchant to conclude, who sayd: Well Maisters, I will esteeme you happy, that you haue directed the wayes of your Pilgrimage better then I haue done, I entreat you, by your holy prayers, to obtaine for me, that I may walke hereafter so happily, and so hastily performe the rest of my way in this mortall life, that God may be glorified, and the repose of my soule assured, vnder the shadow of his mercy.

**[FN] index=165 — P(CORE)=0.381**

> If, it must bee preached, (as heauen and earth must passe awaie, but Gods word shall not passe awaie) then must it bee preached, one of these three waies: Ei∣ther meerly Apostolically, without the helpe of man, (without so much as a staffe (or meerely imperiallie, when a Prince, hath conquered their bodies, that the Preachers may feede their soules; Or mixtly, by discouerie, and trade of mar∣chants; where all temporall meanes are vsed for defence, and security, but none for offence, or crueltie.

**[FN] index=167 — P(CORE)=0.446**

> Bowrd. ... Marchant of Callys.... dyed... 1432. Vnder this inscription these words are engrauen in a trewe Loues knot. Quod servaui perdidi; quod expendi habui; Quod donaui habui, quod negaui perdidi. Stangate. Here sometime stood a small Priory built by the Predecessours of the Prior of Lewes, Foundation of the Priory of Stansgate. about what time I cannot learne; valued to bee yearely worth 43. l. 8. s. 6. d. Saint Osithes. Whose ancient name was Chich, Foundation of Saint o bes.

**[FN] index=208 — P(CORE)=0.283**

> This man is a Harpy that peckes up all the good seed: a great beast (...) breakes through the sense of Gods Law; makes a vast gappe or breach; and as my Text saies, the whole heard followes him. How does Dives in hell now curse (...) flatterers! If thou knowest whose factor thy ill companion is, thou wouldest (...) him. He is such a pleasing murtherer that he tickles thee to death; and like Salomons foole, thou dyest laughing. A good man accompanying an evill, is like a l^ving body bound to a dead corps: noisome and irkesome.

**[FN] index=213 — P(CORE)=0.444**

> A miserable Rape. AT such time as the French made warre in Italy, vnder the raigne of LEVVIS the twelfth, a riche Marchant of Milan, (hauing one onely Sonne called GALEAS, about tenne yeare olde) dyed, leauing his heire a verye great estate, whom the Mother (an honorable and vertuous Gentlewoman) caused to be carefully brought vp, and instructed in all honest and decent exercises. Being come to the age of eighteene yeares, he began on the one part; to vnderstand the estate of his affayres, for that his Mother would not marry any more: and on the other, hee was perswaded by sundry exhortations to containe him-selfe in the way of vertue.

**[FN] index=216 — P(CORE)=0.385**

> O mercenary city and soone to bee ruined by sale if it might finde but a Chapman. Not without reason then haue some found in the word ROMA, Radix Omnium Malorum Avaritia, Covetousnesse is the roote of all mischiefe, 1 Tim. 6. 1^* taking the first letters of those wordes as they lye in their order for the making vp of that name. And not without proper signification Cap. 39. v. 2^* 29.

**[FN] index=223 — P(CORE)=0.356**

> Tenant in tayle maketh a Feoffement and taketh backe an estate in fee, and bindeth him selfe in statute Marchant, and then maketh a Feoffement vpon condition, and after the recognisance is put in execution, and the tenant in taile dyeth, and the heire in taile being within age entreth for the condition broken, he is remitted, and the recognisans auoided, but otherwise it had bin if he had bin of full age: for then he comming in vnder the Estoppell should not haue auoided the Estoppel, nor by consequence the recognisans.8. H. 7. 7.

**[FN] index=236 — P(CORE)=0.246**

> Valleriola had a merchant his patient in the same predicament, and De Pythonis∣sis. Vlricus Molitor out of Austin, hath a story of one that through vehemency of this loue pas∣sion, still thought he saw his mistris present with him, she talked with him, Et commisceri cum eâ vigilans videbatur, still embracing him. Now if this passion of loue can pro∣duce such effects, if it be pleasantly intended, what bitter torments shall it breede, when it is with feare and continuall sorrow, suspition, care, as commonly it is, still accompanied, what an intollerable Iuno nec ira deûm tantum nec tela, nec hostis, quantum tute nones ani∣mis illapsus. Si∣lius Jtal. 15. el, Punic. de a∣more. paine must it be?

**[FN] index=325 — P(CORE)=0.424**

> Read Gua∣ and Paulus Iouius. The Countesse of Sarisbury was beheaded in the tower of London. Damport and Chapman, Countesse of Sarisbu∣ry behea∣ded. Damport & Chapman hanged, L. Dacres of the South put to death two of the Kings guard, were hanged at Greenewich in robbery. The 28. of Iune, Lord Leonard Gray, Deputie Ireland, was beheaded on the Tower hill. The me day were hanged at Saint Thomas Wa∣ ings, Mantile, Royden, and Frowds, Gentlemen, for spoile and murther they had done in Nicholas Pelhams Parke, the Lord of Dacres of the South being in company, and on St. Peters day the Lord Dacres led led from the Tower to Tiburne, and there hanged. Progresse to Yorke.

**[FN] index=343 — P(CORE)=0.275**

> Beeing commaunded to aunswere for his life in regard of this murder, he secretly fled, and as he departed from the citie, uttered (by report) these words, O corrupt citie and set to sale; how soone will it perish, if it may meet with a chapman? A. Posthumius a lieutenant Generall, after he had likewise sought an unfortunat battaile against Iugurtha, amended the matter ful well by making an ignominious and dishonourable peace with him, which the Senat iudged not meet to be observed and kept. Of the LXV. booke. QVintus Caecilius Metellus the Consul in two battailes discomfited Iugurtha and over-ran all Numidis. M. Iun.


---

# L1 evaluation

```text
Confusion matrix:
[[1981    0]
 [   6 1923]]

Classification report:
              precision    recall  f1-score   support

           0      0.997     1.000     0.998      1981
           1      1.000     0.997     0.998      1929

    accuracy                          0.998      3910
   macro avg      0.998     0.998     0.998      3910
weighted avg      0.998     0.998     0.998      3910

ROC AUC: 0.999841
Sparsity diagnostic: 29 of 16198 coefficients are non-zero
(0.2% non-zero, 99.8% zero)
```

## Top positive-weight words (most predictive of CORE = 1)

```text
trade                +174.8028
merchants            +148.5182
merchant             +123.8629
marchants            +89.9237
marchant             +66.2363
staple               +57.3712
factor               +56.8854
adventurers          +42.8608
chapman              +36.4909
adventurer           +31.3605
purser               +28.6055
venturers            +12.0419
ship                 +3.0656
have                 +1.8142
william              +1.6911
```

## Top negative-weight words (most predictive of NEG = 0)

```text
god                  -2.7524
that                 -2.6174
it                   -0.9159
christ               -0.3612
not                  -0.3074
he                   -0.0272
```

## Misclassified chunks

False positives (true NEG, predicted CORE): **0 total**, showing 0.

False negatives (true CORE, predicted NEG): **6 total**, showing 6.

**[FN] index=945 — P(CORE)=0.249**

> Cliffords Inne in Fleetstreet, Thavies Inne in Oldborne, Furnevals Inne in Oldborne, Barnards Inne in Oldborne, Staple Inne in Oldborne, Without the Liberties. Houses of Court. Grayes Inne in Oldborne, Lincolnes Inne in Chancerie∣lane, by the old Temple. Houses of Chancerie without Temple barre, in the liberty of Westminster. Clements Inne, New Inne, Lions Iune, There was sometime an Inne of Ser∣geants in Oldborne, A Serge∣ants Inne in Oldborne as ye may reade of Scroopes Inne, over against Saint An∣drews Church. There was also one other Inne of Chan∣cerie, Chesters Inne, or Strand Inne, in place whereas standeth Sommerset House.

**[FN] index=1237 — P(CORE)=0.022**

> and the waighe of Essex cheese 336 li. averdupois. The sacke of wooll formerly so famoused by the staplers, did Wooll weight. weigh 364 li. averdupois, two waighes of wooll, make a sacke, and 12 sacks make a laste. The last of herrings containeth 10 thousand, and every thou∣sand Herrings measure. containe ten hundred, and every hundred six score or 120. Leade, is sold by the foder, the loade being 175 li. and the Lead weight. fother maketh accordingly 19½. hundred of 112 li. per cent. It is also to be noted, that of this pound of 16 ounces averdu∣pois, Three Quin∣tars in England used. is made in England, three severall quintals, for weighing of sundry sorts of merchandise.

**[FN] index=1259 — P(CORE)=0.435**

> A particular of such necessary provisions as every Adventurer must carry, according to the number of his servants: together with an estimate of their prices. In Victualls. For one man, for a yeere, l. s d Imprimis, eight bushells of meale 2 8 0 Item, two bushellls of Oatmeale 0 9 0 Item, one bushell of Pease 0 4 0 Item, one gallon of Oyle 0 3 6 Item, two gallons of Vinegar 0 2 0 Item, one gallon of Aquavitae 0 2 6 Item, one bushell of Bay-salt 0 2 0 Item, in Sugar, Spice and Fruit 0 6 8 Summ. 3 17 8 In Apparrell.

**[FN] index=2134 — P(CORE)=0.423**

> Both the one and the other is most untrue; for this I can assure you, my selfe being as neare them as any, that hee was so farre either from promising, or putting them in hope, that when first their Secretarie (called as I remember) Signior Ieffrey an Ita∣lian, being sent to treate with the Lord Deputie for grace, was flatly refused: And afterwards their Coronell named Don Seba∣stian, came forth to intreate that they might part with their Armes like Souldiers, at the least with their lives according to the custome of Warre, and Law of Nations, it was strongly denyed him, and tolde him by the Lord Deputie himselfe, that they could not iustly pleade either custome of Warre, or Law of Nations, for that they were not any lawfull Enemies, and if they were, hee willed them to shew by what commission they came thither in∣to another Princes Dominions to warre, whether from the Pope or the King of Spaine, or any other, the which when they said they had not, but were onely adventurers that came to seeke fortune a∣broad, and to serve in warres amongst the Irish, who desired to en∣tertaine them.

**[FN] index=3162 — P(CORE)=0.100**

> If it be the absence of their children that troubles them so much,Absence of children cannot in reason trouble them. that they enioy not ^he companie of them, whom they loue so deerly, first this is too effeminate and too womanish a kind of loue, not to be able to endure their absence, when it is so beneficial vnto them. Secondly, how manie be ^^ ere, that vpon diuers occasions neuer see their children in manie yeares, either because they are marc^ant-venturers, or serue some where in the wa^^es, or beare office in the Common-wea^^h* and their parents are content they should be from th^m, preferring the benefit and commoditie of their children, before their priuate comfort? 14.

**[FN] index=3465 — P(CORE)=0.218**

> Calais in Picardy 111 ll Ordinary weight.92 ll Merchants weight.114 ll The English wooll weight. Genua 102 ll Weight for Spices.85 ll By the great weight. Carga, or Charge, is 270 ll small weight. Marsellis.--111 ll. Saint Antoine.--127 ll. Aquismort. 102 ll. And all France generally 111 ll. Lions weight are some 102 ll, or 94 @ as aforesaid. Mirabel. 102 ll. And all France generally 111 ll. Lions weight are some 102 ll, or 94 @ as aforesaid. Calsada. 102 ll. And all France generally 111 ll. Lions weight are some 102 ll, or 94 @ as aforesaid. Offerte. 102 ll. And all France generally 111 ll. Lions weight are some 102 ll, or 94 @ as aforesaid. SPAINE.
