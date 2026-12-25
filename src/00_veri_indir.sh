#!/bin/bash
# ADIM 0 - Verileri indirir. (Sadece bir kez çalıştırılır; veriler zaten indirildiyse gerek yok.)
#
# Ne yapar?
#   1) Bug Prediction Dataset'in 5 sistemi için 3 CSV dosyasını indirir.
#   2) Apache Lucene'in 10 sürümünün kaynak kodunu GitHub'dan indirip açar.
#
# Çalıştırma (proje kök klasöründen):
#   bash proje1-hibrit/src/00_veri_indir.sh

set -e
KOK="$(cd "$(dirname "$0")/.." && pwd)"     # proje1-hibrit/
HAM="$KOK/data/raw"

echo ">> 1/2 Bug Prediction Dataset indiriliyor..."
for s in eclipse equinox lucene mylyn pde; do
  mkdir -p "$HAM/bpd/$s"
  for f in single-version-ck-oo.csv bug-metrics.csv change-metrics.csv; do
    curl -sL -o "$HAM/bpd/$s/$f" "https://bug.inf.usi.ch/data/$s/$f"
  done
  echo "   $s tamam"
done

echo ">> 2/2 Lucene kaynak kodları indiriliyor..."
mkdir -p "$HAM/lucene-src"
for v in 1.9.1 2.0.0 2.1.0 2.2.0 2.3.0 2.3.2 2.4.0 2.4.1 2.9.0 3.0.0; do
  curl -sL -o "$HAM/lucene-src/lucene-$v.tar.gz" \
    "https://github.com/apache/lucene/archive/refs/tags/releases/lucene/$v.tar.gz"
  mkdir -p "$HAM/lucene-src/$v"
  tar -xzf "$HAM/lucene-src/lucene-$v.tar.gz" -C "$HAM/lucene-src/$v" --strip-components=1
  echo "   $v: $(find "$HAM/lucene-src/$v/src/java" -name '*.java' | wc -l | tr -d ' ') java dosyası"
done

echo ">> Bitti."
