package main

import "strings"

// blockedCountryCodes lists ISO 3166-1 alpha-2 jurisdictions where stet-cloud will not rent GPUs:
// comprehensive OFAC / Russia-Belarus sanctions (RU, BY, IR, KP, CU, SY) plus China and its
// Special Administrative Regions (CN, HK, MO) under US AI/compute export-control policy.
var blockedCountryCodes = map[string]bool{
	"CN": true, // China
	"HK": true, // Hong Kong SAR
	"MO": true, // Macau SAR
	"RU": true, // Russia
	"BY": true, // Belarus
	"IR": true, // Iran
	"KP": true, // North Korea
	"CU": true, // Cuba
	"SY": true, // Syria
}

// blockedCountryAliases maps ISO 3166-1 alpha-3 codes and common English names to their blocked
// alpha-2 code for markets whose geolocation strings omit the two-letter suffix.
var blockedCountryAliases = map[string]string{
	"CHN":                                   "CN",
	"CHINA":                                 "CN",
	"PRC":                                   "CN",
	"PEOPLES REPUBLIC OF CHINA":             "CN",
	"PEOPLE'S REPUBLIC OF CHINA":            "CN",
	"HKG":                                   "HK",
	"HONG KONG":                             "HK",
	"MAC":                                   "MO",
	"MACAU":                                 "MO",
	"MACAO":                                 "MO",
	"RUS":                                   "RU",
	"RUSSIA":                                "RU",
	"RUSSIAN FEDERATION":                    "RU",
	"BLR":                                   "BY",
	"BELARUS":                               "BY",
	"IRN":                                   "IR",
	"IRAN":                                  "IR",
	"ISLAMIC REPUBLIC OF IRAN":              "IR",
	"PRK":                                   "KP",
	"NORTH KOREA":                           "KP",
	"DPRK":                                  "KP",
	"DEMOCRATIC PEOPLE'S REPUBLIC OF KOREA": "KP",
	"DEMOCRATIC PEOPLES REPUBLIC OF KOREA":  "KP",
	"CUB":                                   "CU",
	"CUBA":                                  "CU",
	"SYR":                                   "SY",
	"SYRIA":                                 "SY",
	"SYRIAN ARAB REPUBLIC":                  "SY",
}

// blockedRegion reports whether a provider region/geolocation string (such as Vast's "China, CN"
// or ", CN", Clore/Lium's "RU", or ISO-3166-2 / cloud region codes like "cn-north-1") resolves to
// a blocked jurisdiction, returning the normalized ISO alpha-2 code when blocked.
func blockedRegion(region string) (string, bool) {
	region = strings.TrimSpace(region)
	if region == "" {
		return "", false
	}
	parts := strings.FieldsFunc(region, func(r rune) bool {
		return r == ',' || r == '/' || r == ';' || r == '(' || r == ')'
	})
	for _, raw := range parts {
		tok := strings.ToUpper(strings.TrimSpace(raw))
		if tok == "" {
			continue
		}
		if blockedCountryCodes[tok] {
			return tok, true
		}
		if code, ok := blockedCountryAliases[tok]; ok {
			return code, true
		}
		if prefix, _, ok := strings.Cut(tok, "-"); ok && blockedCountryCodes[prefix] {
			return prefix, true
		}
	}
	return "", false
}
