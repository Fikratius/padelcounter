set -eu
readarray -t urls <urls
work(){ i=$1; a=$2; b=$3; url="${urls[$((i-1))]}"; z="real14/c${i}_$a"
 url="${url/https:\/\/www.dropbox.com/https:\/\/dl.dropboxusercontent.com}&swoosh14=$a"
 curl -fLsS --retry 1 --max-time 100 -r "$a-$b" "$url" -D "$z.headers" -o "$z"
 grep -qi "content-range: bytes $a-$b/" "$z.headers"
 test "$(stat -c%s "$z")" -eq "$((b-a+1))"
}
for i in 1 2;do for a in 1460000000 1680000000;do work "$i" "$a" "$((a+219999999))" & done;done
wait
for i in 1 2;do
 for a in 1460000000 1680000000;do test "$(stat -c%s real14/c${i}_$a)" -eq 220000000; grep -qi "content-range: bytes $a-$((a+219999999))/" "real14/c${i}_$a.headers";done
 cat "real10/full/head$i" "real14/c${i}_1460000000" "real14/c${i}_1680000000" >"real14/head$i"
done
