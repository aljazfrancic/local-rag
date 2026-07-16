# IT navodila za zaposlene — Primer d.o.o.

*Različica 4.2, februar 2026. Pripravila služba za informatiko.*

## VPN dostop

Za delo od doma je obvezen VPN. Uporabljamo **WireGuard**; konfiguracijsko
datoteko prejmete ob nastopu dela na službeni e-naslov.

1. Namestite odjemalca z interne strani **intranet.primer.si/vpn**.
2. Uvozite datoteko `primer-vpn.conf`.
3. Povežete se s klikom na *Activate*; uspešna povezava pokaže zeleno ikono.

VPN seja poteče po **12 urah** in jo je treba ročno obnoviti. Dostop do
produkcijskih strežnikov je mogoč izključno prek VPN, tudi iz pisarne.

## Menjava gesla

Geslo se obvezno zamenja **vsakih 180 dni**. Postopek:

1. Odprite **geslo.primer.si** v brskalniku.
2. Prijavite se s trenutnim geslom in potrdite prijavo v aplikaciji Authenticator.
3. Izberite *Zamenjaj geslo* in vnesite novo geslo.
4. Novo geslo začne veljati takoj; na vseh napravah se morate prijaviti znova.

Zahteve za geslo: najmanj **14 znakov**, vsaj ena velika črka, ena številka in en
poseben znak. Zadnjih 10 gesel ni mogoče ponovno uporabiti. Če geslo pozabite,
pokličite IT podporo — ponastavitveni žeton velja 30 minut.

## Dvofaktorska avtentikacija (2FA)

2FA je obvezna za vse račune. Uporabljamo aplikacijo **Microsoft Authenticator**
(dovoljen je tudi strojni ključ YubiKey, ki ga na prošnjo izda IT služba).
Nastavitev: **intranet.primer.si/2fa** → *Registriraj napravo* → skenirajte QR
kodo. Ob menjavi telefona 2FA prenesete sami; če dostop izgubite, ga lahko
obnovi samo IT podpora ob osebni identifikaciji.

## IT podpora

- E-pošta: **podpora@primer.si**
- Telefon: **01 234 56 78** (interna **456**)
- Delovni čas: ponedeljek–petek **7.00–17.00**
- Nujne okvare izven delovnega časa: dežurni telefon **041 234 567**
  (samo za izpade produkcije)

Zahtevke oddajte prek sistema **Jira Service Desk** (servicedesk.primer.si);
telefon uporabite le za nujne primere. Odzivni čas za običajne zahtevke je en
delovni dan.

## Varnostna pravila

- Službenih gesel **nikoli** ne delite, tudi z IT podporo ne — podpora gesla
  nikoli ne zahteva.
- Sumljivo e-pošto prijavite z gumbom *Prijavi phishing* v Outlooku; ne klikajte
  povezav in ne odpirajte prilog.
- Prenosnike ob odhodu z delovnega mesta zaklenite (Win+L) in jih ne puščajte
  v avtomobilu.
- USB ključki neznanega izvora so prepovedani; za izmenjavo datotek uporabljajte
  interni **Nextcloud** (oblak.primer.si).
- Namestitev programske opreme, ki ni v internem katalogu, mora odobriti IT
  služba prek Jira zahtevka.
- Izgubo ali krajo naprave prijavite IT podpori **v roku 4 ur**, da lahko
  napravo oddaljeno izbrišemo.
