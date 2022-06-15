function check_old {
  old_extensions=$(find source/extensions/ -mindepth 1 -maxdepth 1 -type d \
                   '!' -exec test -e "{}/config/extension.toml" ';' \
                   -and \
                   '!' -exec test -e "{}/extension.toml" ';' \
                   -print)
  if [[ "$old_extensions" != "" ]]; then
      echo "Remove $old_extensions first"
      return 1
  fi
  return 0
}

function purge {
  ret=0
  for DIR in source/extensions/*
  do
    files=$(find $DIR -type f '!' \( -name \*.pyc -or -name \*.so -or -name \*.pts -or -name \*.md -or -name \*.png -or -name \*.rst -or -name \*.yml \) )
    if [[ "$files" == "" ]]; then
        echo "Removing $DIR"
        rm -rf $DIR
        ret=1
    fi
  done
  return "$ret"
}


function check {
  old_extensions=$(find source/extensions/ -mindepth 1 -maxdepth 1 -type d \
                   '!' -exec test -e "{}/config/extension.toml" ';' \
                   -and \
                   '!' -exec test -e "{}/extension.toml" ';' \
                   -print | grep -v vscode | xargs)
  if [[ "$old_extensions" != "" ]]; then
      echo "Remove these directories"
      echo "$old_extensions"
      # return 0
      return 1
  fi
  return 0
}

purge
check
