#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
set -eu
cd obj
CFLAGS="-I../boinc -I../boinc/lib -I../boinc/api -I../boinc/lib/mac -O2 -Wno-deprecated-declarations"
clang++ -std=c++14 $CFLAGS -c ../boinc/api/{boinc_api,graphics2_util}.cpp ../boinc/lib/{app_ipc,base64,cc_config,coproc,diagnostics,filesys,hostinfo,md5,md5_file,mem_usage,mfile,miofile,msg_log,network,notice,opencl_boinc,parse,prefs,procinfo,proc_control,project_init,proxy_info,sched_msgs,shmem,str_util,url,util,procinfo_mac}.cpp ../boinc/lib/mac/{mac_backtrace,mac_spawn,mac_branding}.cpp
clang $CFLAGS -c ../boinc/lib/mac/Q*.c
ar rcs ../libboinc.a *.o
